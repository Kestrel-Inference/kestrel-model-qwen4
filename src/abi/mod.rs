// SPDX-License-Identifier: Apache-2.0

//! Model Package ABI v1.0 adapter for Qwen4-MoE models.
//!
//! This cdylib wraps the Qwen4 engine and model implementation behind the
//! versioned model package C ABI so the pure-Rust host loader can load model
//! implementations independently from the host binary. It contains no
//! backend/vendor logic.

mod engine;
mod helpers;
mod options;
mod protocol;

use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
    KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
    KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_MODEL_CAP_VISION,
    KESTREL_MODEL_PLUGIN_INFO_SIZE, KESTREL_OK, KestrelModelApi, KestrelModelPlugin,
    KestrelModelPluginInfo, KestrelStatus,
};

use helpers::copy_fixed;

const PLUGIN_NAME: &[u8] = b"kestrel-model-qwen4";
const PACKAGE_VERSION: &[u8] = b"1.0.0";
const MODEL_FAMILY: &[u8] = b"qwen4_moe";
const MODEL_ARCHITECTURE: &[u8] = b"qwen4exp";

const CAPABILITY_MASK: u64 = KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
    | KESTREL_MODEL_CAP_QSA
    | KESTREL_MODEL_CAP_DRAFTER_DFLASH2
    | KESTREL_MODEL_CAP_TOKENIZER
    | KESTREL_MODEL_CAP_CHAT
    | KESTREL_MODEL_CAP_TOOLS
    | KESTREL_MODEL_CAP_REASONING
    | KESTREL_MODEL_CAP_VISION;

#[repr(C)]
struct Qwen4PluginHandle {
    _private: u8,
}

static MODEL_API: KestrelModelApi = KestrelModelApi {
    struct_size: std::mem::size_of::<KestrelModelApi>() as u32,
    abi_major: KESTREL_MODEL_ABI_MAJOR,
    abi_minor: KESTREL_MODEL_ABI_MINOR,
    flags: 0,
    plugin_release: Some(plugin_release),
    engine_create: Some(engine::engine_create),
    engine_destroy: Some(engine::engine_destroy),
    engine_generate: Some(engine::engine_generate),
    engine_stats: Some(engine::engine_stats),
    protocol_create: Some(protocol::protocol_create),
    protocol_destroy: Some(protocol::protocol_destroy),
    protocol_model_info: Some(protocol::protocol_model_info),
    protocol_tokenize: Some(protocol::protocol_tokenize),
    protocol_detokenize: Some(protocol::protocol_detokenize),
    protocol_chat_render: Some(protocol::protocol_chat_render),
    protocol_output_parser_create: Some(protocol::protocol_output_parser_create),
    output_parser_destroy: Some(protocol::output_parser_destroy),
    output_parser_push: Some(protocol::output_parser_push),
};

/// # Safety
///
/// `out` must be null or point to a writable `KestrelModelPluginInfo` whose
/// first field (`struct_size`) is readable and whose size is at least
/// `KESTREL_MODEL_PLUGIN_INFO_SIZE` when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_query_v1(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelModelPluginInfo,
) -> KestrelStatus {
    if want_major != KESTREL_MODEL_ABI_MAJOR || want_minor != KESTREL_MODEL_ABI_MINOR {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: `out` is non-null. Read only struct_size before writing within it.
    let caller_size = unsafe { (*out).struct_size };
    if (caller_size as usize) < KESTREL_MODEL_PLUGIN_INFO_SIZE as usize {
        return KESTREL_ERR_INVALID_ARG;
    }
    let mut info = KestrelModelPluginInfo {
        struct_size: std::mem::size_of::<KestrelModelPluginInfo>() as u32,
        abi_major: KESTREL_MODEL_ABI_MAJOR,
        abi_minor: KESTREL_MODEL_ABI_MINOR,
        reserved0: 0,
        name: [0; 64],
        package_version: [0; 32],
        model_family: [0; 64],
        architecture: [0; 64],
        capability_mask: CAPABILITY_MASK,
        reserved1: 0,
    };
    copy_fixed(&mut info.name, PLUGIN_NAME);
    copy_fixed(&mut info.package_version, PACKAGE_VERSION);
    copy_fixed(&mut info.model_family, MODEL_FAMILY);
    copy_fixed(&mut info.architecture, MODEL_ARCHITECTURE);
    // SAFETY: caller validated struct_size >= KESTREL_MODEL_PLUGIN_INFO_SIZE;
    // copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&info as *const KestrelModelPluginInfo).cast::<u8>(),
            out.cast::<u8>(),
            std::mem::size_of::<KestrelModelPluginInfo>(),
        )
    };
    KESTREL_OK
}

/// # Safety
///
/// `plugin_out` and `api_out` must be valid writable out-pointers. On success
/// the caller owns the returned plugin handle and must release it through
/// `KestrelModelApi::plugin_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_open_v1(
    abi_major: u32,
    abi_minor: u32,
    plugin_out: *mut *mut KestrelModelPlugin,
    api_out: *mut *const KestrelModelApi,
) -> KestrelStatus {
    if abi_major != KESTREL_MODEL_ABI_MAJOR || abi_minor != KESTREL_MODEL_ABI_MINOR {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if plugin_out.is_null() || api_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let handle = Box::new(Qwen4PluginHandle { _private: 0 });
    let raw = Box::into_raw(handle).cast::<KestrelModelPlugin>();
    // SAFETY: both out pointers are non-null and valid.
    unsafe {
        *plugin_out = raw;
        *api_out = &MODEL_API;
    }
    KESTREL_OK
}

unsafe extern "C" fn plugin_release(plugin: *mut KestrelModelPlugin) -> KestrelStatus {
    if plugin.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: pointer was produced by Box::into_raw in open and is released once.
    unsafe {
        drop(Box::from_raw(plugin.cast::<Qwen4PluginHandle>()));
    }
    KESTREL_OK
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::ptr::null_mut;

    use kestrel_model_abi::{
        KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
        KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE, KESTREL_OK, KestrelModelApi,
        empty_model_plugin_info,
    };

    use super::{
        MODEL_API, kestrel_model_plugin_open_v1, kestrel_model_plugin_query_v1, plugin_release,
    };

    #[test]
    fn query_reports_v1_0_info_and_capabilities() {
        let mut info = empty_model_plugin_info();
        let status = unsafe {
            kestrel_model_plugin_query_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut info,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert_eq!(info.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(info.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(&info.name[..19], b"kestrel-model-qwen4");
        assert_eq!(info.name[19], 0);
        assert_eq!(&info.package_version[..6], b"1.0.0\0");
        assert_ne!(info.capability_mask, 0);

        let mut info = empty_model_plugin_info();
        assert_eq!(
            unsafe { kestrel_model_plugin_query_v1(2, 0, &mut info) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe { kestrel_model_plugin_query_v1(1, 1, &mut info) },
            KESTREL_ERR_UNSUPPORTED
        );
        info.struct_size = 32;
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR,
                    &mut info,
                )
            },
            KESTREL_ERR_INVALID_ARG
        );
    }

    #[test]
    fn open_returns_complete_v1_0_vtable_with_all_protocol_entries() {
        assert_eq!(
            size_of::<KestrelModelApi>(),
            KESTREL_MODEL_API_SIZE as usize
        );
        let mut plugin: *mut _ = null_mut();
        let mut api: *const KestrelModelApi = null_mut();
        let status = unsafe {
            kestrel_model_plugin_open_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut plugin,
                &mut api,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert!(!plugin.is_null());
        assert!(!api.is_null());
        let table = unsafe { &*api };
        assert_eq!(table.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert!(table.plugin_release.is_some());
        assert!(table.engine_create.is_some());
        assert!(table.engine_destroy.is_some());
        assert!(table.engine_generate.is_some());
        assert!(table.engine_stats.is_some());
        assert!(table.protocol_create.is_some());
        assert!(table.protocol_destroy.is_some());
        assert!(table.protocol_model_info.is_some());
        assert!(table.protocol_tokenize.is_some());
        assert!(table.protocol_detokenize.is_some());
        assert!(table.protocol_chat_render.is_some());
        assert!(table.protocol_output_parser_create.is_some());
        assert!(table.output_parser_destroy.is_some());
        assert!(table.output_parser_push.is_some());
        assert_eq!(unsafe { plugin_release(plugin) }, KESTREL_OK);
        assert_eq!(
            unsafe { kestrel_model_plugin_open_v1(2, 0, &mut plugin, &mut api) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR + 1, &mut plugin, &mut api)
            },
            KESTREL_ERR_UNSUPPORTED
        );
    }

    #[test]
    fn static_api_matches_manifest_version() {
        assert_eq!(MODEL_API.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(MODEL_API.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(MODEL_API.struct_size, KESTREL_MODEL_API_SIZE);
    }
}
