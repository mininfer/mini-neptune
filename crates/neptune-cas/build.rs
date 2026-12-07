use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const LEAN_TOOLCHAIN: &str = include_str!("lean/lean-toolchain");
const LEAN_RUNTIME_LIBS: &[(&str, &str)] = &[
    ("leancpp", "lib/lean/libleancpp.a"),
    ("Init", "lib/lean/libInit.a"),
    ("Std", "lib/lean/libStd.a"),
    ("Lean", "lib/lean/libLean.a"),
    ("leanrt", "lib/lean/libleanrt.a"),
    ("cadical", "lib/lean/libcadical.a"),
    ("gmp", "lib/libgmp.a"),
    ("uv", "lib/libuv.a"),
    ("ssl", "lib/libssl.a"),
    ("crypto", "lib/libcrypto.a"),
];

fn setting(key: &str) -> Option<OsString> {
    println!("cargo:rerun-if-env-changed={key}");
    env::var_os(key)
}

fn lean_prefix() -> PathBuf {
    for key in ["PATH", "ELAN_HOME", "HOME"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let toolchain = LEAN_TOOLCHAIN.trim();
    let hint = format!(
        "NeptuneCAS requires {toolchain}. Install elan and run `elan toolchain install {toolchain}`."
    );
    // Elan may install a toolchain when running a command. Keep downloads out of Cargo builds.
    let installed = Command::new("elan")
        .args(["toolchain", "list"])
        .output()
        .unwrap_or_else(|error| panic!("{hint}\n{error}"));
    assert!(
        installed.status.success(),
        "{hint}\n{}",
        String::from_utf8_lossy(&installed.stderr)
    );
    assert!(
        String::from_utf8_lossy(&installed.stdout)
            .lines()
            .any(|line| line.split_whitespace().next() == Some(toolchain)),
        "{hint}"
    );
    let out = Command::new("elan")
        .args(["run", toolchain, "lean", "--print-prefix"])
        .output()
        .unwrap_or_else(|error| panic!("{hint}\n{error}"));
    assert!(
        out.status.success(),
        "{hint}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let prefix = String::from_utf8(out.stdout).expect("read Lean installation prefix");
    let prefix = fs::canonicalize(prefix.trim()).expect("locate Lean installation");
    println!(
        "cargo:rerun-if-changed={}",
        prefix.join("bin/lean").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        prefix.join("bin/lake").display()
    );
    prefix
}

fn copy_lean_modules(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create staged Lean module directory");
    for entry in fs::read_dir(src).expect("read Lean module directory") {
        let entry = entry.expect("read Lean module");
        let path = entry.path();
        let staged = dst.join(entry.file_name());
        if path.is_dir() {
            copy_lean_modules(&path, &staged);
        } else if path.extension().is_some_and(|ext| ext == "lean") {
            fs::copy(path, staged).expect("stage Lean module");
        }
    }
}

fn stage_lean_sources(dst: &Path) {
    let src = Path::new("lean");
    for layer in ["Define", "Solver"] {
        let path = src.join(layer);
        let staged = dst.join(layer);
        println!("cargo:rerun-if-changed={}", path.display());
        // Replace each source directory so removed modules cannot satisfy an import.
        if staged.exists() {
            fs::remove_dir_all(&staged).expect("clear staged Lean sources");
        }
        copy_lean_modules(&path, &staged);
    }
    for file in [
        "lakefile.toml",
        "lean-toolchain",
        "lake-manifest.json",
        "NeptuneCAS.lean",
        "Audit.lean",
    ] {
        let path = src.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        fs::copy(path, dst.join(file)).expect("stage Lean package file");
    }
}

fn find_initializer(archive: &Path) -> String {
    let out = Command::new("nm")
        .args(["-g", "-P"])
        .arg(archive)
        .output()
        .expect("run nm on libNeptuneCAS.a");
    assert!(out.status.success(), "nm failed on {}", archive.display());
    let text = String::from_utf8_lossy(&out.stdout);
    for prefix in ["runtime_initialize_", "initialize_"] {
        if let Some(sym) = text.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            let symbol = fields.next()?;
            let kind = fields.next()?;
            let symbol = symbol.strip_prefix('_').unwrap_or(symbol);
            (kind == "T" && symbol.starts_with(prefix) && symbol.ends_with("_NeptuneCAS"))
                .then(|| symbol.to_owned())
        }) {
            return sym;
        }
    }
    panic!("missing NeptuneCAS initializer in {}", archive.display());
}

fn link_or_copy(src: &Path, dst: &Path) {
    let _ = fs::remove_file(dst);
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst).unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
    }
}

fn link_lean(prefix: &Path, lib_dir: &Path, cas_archive: PathBuf, macos: bool) {
    fs::create_dir_all(lib_dir).expect("create neptune-lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    let archives = LEAN_RUNTIME_LIBS.iter().map(|&(name, relative)| {
        let path = prefix.join(relative);
        println!("cargo:rerun-if-changed={}", path.display());
        (name, path)
    });
    let archives = std::iter::once(("cas", cas_archive)).chain(archives);
    if macos {
        for (name, path) in archives {
            link_or_copy(&path, &lib_dir.join(format!("libneptune_rt_{name}.a")));
            println!("cargo:rustc-link-lib=static:-bundle=neptune_rt_{name}");
        }
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        // Lean's runtime archives reference one another. One archive lets the ELF linker
        // resolve those references when Cargo links the final binary.
        let cxx = ["lib/libc++.a", "lib/libc++abi.a"].map(|file| {
            let path = prefix.join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            path
        });
        let bundle = lib_dir.join("libneptune_rt_cas.a");
        if bundle.exists() {
            fs::remove_file(&bundle).expect("remove previous NeptuneCAS runtime archive");
        }
        let out = Command::new(prefix.join("bin/llvm-ar"))
            .arg("qcsL")
            .arg(&bundle)
            .args(archives.map(|(_, path)| path).chain(cxx))
            .output()
            .expect("run llvm-ar to combine the Lean archives");
        assert!(
            out.status.success(),
            "combine Lean archives failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        println!("cargo:rustc-link-lib=static:-bundle=neptune_rt_cas");
    }
}

fn query_lake(
    prefix: &Path,
    stage: &Path,
    deployment: Option<&str>,
    config: &str,
    target: &str,
) -> String {
    let mut lake = Command::new(prefix.join("bin/lake"));
    lake.args([
        "-f",
        config,
        "--wfail",
        "--no-cache",
        "--quiet",
        "query",
        target,
    ])
    .current_dir(stage)
    .env("LEAN_SYSROOT", prefix)
    .env("LAKE_ARTIFACT_CACHE", "false");
    if let Some(version) = deployment {
        lake.env("MACOSX_DEPLOYMENT_TARGET", version);
    }
    let out = lake.output().expect("invoke lake query");
    assert!(
        out.status.success(),
        "lake query {target} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("read Lake query output")
}

/// Run the same elaboration-time checks as Lake against the exact modules
/// used to build the archive. Lean reports a failed check as a command error.
fn audit_solver(prefix: &Path, stage: &Path) {
    let audit = fs::File::open(stage.join("Audit.lean")).expect("open Lean solver audit");
    let out = Command::new(prefix.join("bin/lean"))
        .args(["--stdin", "-DwarningAsError=true"])
        .current_dir(stage)
        .env("LEAN_SYSROOT", prefix)
        .env("LEAN_PATH", stage.join(".lake/build/lib/lean"))
        .stdin(audit)
        .output()
        .expect("run Lean solver audit");
    assert!(
        out.status.success(),
        "NeptuneCAS proof audit failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let host = env::var("HOST").unwrap();
    let target = env::var("TARGET").unwrap();
    let macos = target == "aarch64-apple-darwin";
    let linux = matches!(
        target.as_str(),
        "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu"
    );
    assert!(
        host == target && (macos || linux),
        "NeptuneCAS requires a native Apple Silicon macOS or glibc Linux build (host {host}, target {target})"
    );
    let prefix = lean_prefix();

    let deployment = macos.then(|| {
        setting("MACOSX_DEPLOYMENT_TARGET")
            .unwrap_or_else(|| "15.0".into())
            .into_string()
            .expect("invalid MACOSX_DEPLOYMENT_TARGET")
    });
    if let Some(version) = &deployment {
        println!("cargo:rustc-env=MACOSX_DEPLOYMENT_TARGET={version}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let stage_dir = out_dir.join("lean-solution");
    stage_lean_sources(&stage_dir);

    // The developer build discovers all modules. Archive only the FFI entry and its imports.
    let imports = query_lake(
        &prefix,
        &stage_dir,
        deployment.as_deref(),
        "lakefile.toml",
        "+NeptuneCAS:transImports",
    );
    let modules: Vec<_> = std::iter::once("NeptuneCAS")
        .chain(imports.lines())
        .collect();
    let native_config = "lakefile.native.toml";
    fs::write(
        stage_dir.join(native_config),
        format!(
            "name = \"neptune_cas\"\n\n[[lean_lib]]\nname = \"NeptuneCAS\"\nglobs = {modules:?}\n"
        ),
    )
    .expect("write native Lean package configuration");
    let archive_path = query_lake(
        &prefix,
        &stage_dir,
        deployment.as_deref(),
        native_config,
        "NeptuneCAS:static",
    );
    let cas_archive = fs::canonicalize(archive_path.trim()).expect("locate libNeptuneCAS.a");
    audit_solver(&prefix, &stage_dir);
    let init_sym = find_initializer(&cas_archive);

    let bridge_source = "src/bridge.c";
    println!("cargo:rerun-if-changed={bridge_source}");
    let mut bridge = cc::Build::new();
    bridge
        .file(bridge_source)
        .include(prefix.join("include"))
        .define("NEPTUNE_CAS_INIT", init_sym.as_str())
        .flag("-std=c11");
    if let Some(version) = &deployment {
        bridge.flag(format!("-mmacosx-version-min={version}"));
    }
    bridge.compile("neptune_cas_bridge");

    link_lean(&prefix, &out_dir.join("neptune-lib"), cas_archive, macos);
}
