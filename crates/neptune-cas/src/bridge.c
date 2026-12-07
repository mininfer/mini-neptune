#include <lean/lean.h>
#include <pthread.h>
#include <string.h>

_Static_assert(LEAN_VERSION_MAJOR == 4 && LEAN_VERSION_MINOR == 36 && LEAN_VERSION_PATCH == 0,
               "NeptuneCAS requires the Lean 4.36.0 ABI");

extern lean_obj_res NEPTUNE_CAS_INIT(uint8_t builtin);
extern lean_obj_res neptune_cas_solve_v4(lean_obj_arg req);
extern void lean_initialize_thread(void);
extern void lean_finalize_thread(void);

static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_key_t attached;
static bool ready;

static void detach_thread(void *marker) {
    (void)marker;
    lean_finalize_thread();
}

static void initialize(void) {
    if (pthread_key_create(&attached, detach_thread) != 0) return;
    if (pthread_setspecific(attached, &attached) != 0) {
        pthread_key_delete(attached);
        return;
    }
    // The 4.36 initializer itself brings up the runtime (including this thread).
    lean_obj_res res = NEPTUNE_CAS_INIT(1);
    lean_io_mark_end_initialization();
    ready = lean_io_result_is_ok(res);
    lean_dec_ref(res);
}

static bool enter_lean(void) {
    if (pthread_once(&once, initialize) != 0 || !ready) return false;
    if (pthread_getspecific(attached) == NULL) {
        if (pthread_setspecific(attached, &attached) != 0) return false;
        lean_initialize_thread();
    }
    return true;
}

enum { MAX_REQUEST_BYTES = 1024 * 1024, MAX_RESPONSE_BYTES = 1024 * 1024 };
typedef void (*copy_response)(void *ctx, const uint8_t *bytes, size_t len);

void neptune_cas_call(const uint8_t *req, size_t len, void *ctx, copy_response copy) {
    if (len > MAX_REQUEST_BYTES || !enter_lean()) return;
    lean_obj_res input = lean_alloc_sarray(1, len, len);
    if (len != 0) memcpy(lean_sarray_cptr(input), req, len);

    // @[export] consumes this reference, even if the source uses a suppressed @&.
    // In particular, the result may be the very same reference as the input.
    lean_obj_res out = neptune_cas_solve_v4(input);
    if (!lean_is_scalar(out) && lean_is_sarray(out) && lean_sarray_elem_size(out) == 1) {
        size_t size = lean_sarray_size(out);
        if (size <= MAX_RESPONSE_BYTES) copy(ctx, lean_sarray_cptr(out), size);
    }
    lean_dec(out);
}
