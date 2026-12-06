//! Attributes for mini-neptune's Rust integration test target.
use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Error, Expr, FnArg, Ident, ItemFn, MetaNameValue, ReturnType, Token, Type, parse_macro_input,
    punctuated::Punctuated,
};

/// Generate isolated Burn/Neptune parity and routing tests for a synchronous Burn graph.
/// `cases` supplies named argument tuples; `route = Observe` generates only parity.
#[proc_macro_attribute]
pub fn mini_neptune_tests(args: TokenStream, item: TokenStream) -> TokenStream {
    let options =
        parse_macro_input!(args with Punctuated::<MetaNameValue, Token![,]>::parse_terminated);
    let graph = parse_macro_input!(item as ItemFn);
    expand(options, graph)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn expand(
    options: Punctuated<MetaNameValue, Token![,]>,
    graph: ItemFn,
) -> syn::Result<proc_macro2::TokenStream> {
    let sig = &graph.sig;
    if sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || matches!(sig.output, ReturnType::Default)
    {
        return Err(Error::new_spanned(
            sig,
            "expected a synchronous, safe, non-generic Burn function with a return value",
        ));
    }
    let mut cases = None;
    let mut tolerance = None;
    let mut route = None;
    for option in options {
        match option.path.get_ident().map(Ident::to_string).as_deref() {
            Some("cases") if cases.is_none() => cases = Some(option.value),
            Some("tol") if tolerance.is_none() => tolerance = Some(option.value),
            Some("route") if route.is_none() => {
                let Expr::Path(value) = &option.value else {
                    return Err(Error::new_spanned(option, "expected a routing policy"));
                };
                let policy = value.path.get_ident().ok_or_else(|| {
                    Error::new_spanned(value, "expected a Route variant such as Target or Observe")
                })?;
                route = Some(policy.clone());
            }
            _ => {
                return Err(Error::new_spanned(
                    option.path,
                    "unknown or repeated option (expected route, tol, or cases)",
                ));
            }
        }
    }

    let name = &sig.ident;
    let register = format_ident!("__mini_neptune_cases_{name}");
    let route = route.unwrap_or_else(|| format_ident!("Target"));
    let tol = tolerance
        .map(|x| quote!(#x))
        .unwrap_or_else(|| quote!(crate::utils::Tol::new(2e-7, 3e-5)));
    let mut takes_device = false;
    let mut types = Vec::new();
    for (i, arg) in sig.inputs.iter().enumerate() {
        let FnArg::Typed(arg) = arg else {
            return Err(Error::new_spanned(arg, "expected a free function"));
        };
        if i == 0
            && let Type::Reference(r) = arg.ty.as_ref()
            && r.mutability.is_none()
            && let Type::Path(p) = r.elem.as_ref()
            && p.path.segments.last().is_some_and(|s| s.ident == "Device")
        {
            takes_device = true;
        } else {
            types.push(&arg.ty);
        }
    }
    let inputs: Vec<_> = (0..types.len())
        .map(|i| format_ident!("input_{i}"))
        .collect();
    let mut storage = Vec::new();
    let mut arguments = Vec::new();
    for (ty, var) in types.iter().zip(&inputs) {
        match ty.as_ref() {
            Type::Reference(r) if r.mutability.is_none() => {
                storage.push(r.elem.as_ref());
                arguments.push(quote!(&#var));
            }
            Type::Reference(_) => {
                return Err(Error::new_spanned(
                    ty,
                    "use an owned or shared input for a matrix graph",
                ));
            }
            owned => {
                storage.push(owned);
                arguments.push(quote!(#var));
            }
        }
    }
    let device_arg = takes_device.then(|| quote!(_dev,));
    let call = quote! {
        matrix.case(label, crate::utils::Route::#route, #tol, |_dev| {
            crate::utils::IntoOutputs::into_outputs(self::#name(#device_arg #(#arguments),*))
        });
    };
    let variants = if let Some(fixtures) = cases {
        quote! {
            let device = matrix.device().clone();
            for (label, #(#inputs,)*) in (#fixtures)(&device) {
                #call
            }
        }
    } else if inputs.is_empty() {
        quote! { let label = stringify!(#name); #call }
    } else {
        let indices = 0..inputs.len();
        quote! {
            for (label, shape) in crate::utils::DEFAULT_SHAPES {
                if !matrix.selects(label) { continue; }
                #(let #inputs: #storage = crate::utils::fixture_tensor(matrix.device(), shape, #indices);)*
                #call
            }
        }
    };
    let routing = (route != "Observe").then(|| quote! {
        #[test]
        fn routing() { crate::utils::run(concat!(module_path!(), "::routing"), super::#register, true); }
    });
    Ok(quote! {
        #graph
        #[cfg(test)]
        fn #register(matrix: &mut crate::utils::Matrix) { #variants }
        #[cfg(test)]
        mod #name {
            #[test]
            fn parity() { crate::utils::run(concat!(module_path!(), "::parity"), super::#register, false); }
            #routing
        }
    })
}
