//! The GPU code that the denoise and the photo stitch share (feature `gpu`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Why there is no GPU.
#[derive(Debug)]
pub(crate) enum Fail {
    /// There is no GPU that can do it (no adapter, a software adapter, or limits that are too low).
    Unavailable(String),
    /// The setup of a GPU failed (the device or the shader).
    Failed(String),
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fail::Unavailable(reason) => f.write_str(reason),
            Fail::Failed(reason) => write!(f, "the setup of the GPU failed: {reason}"),
        }
    }
}

/// The adapter of the fastest GPU. A GPU that is a processor (a software adapter) is used only if `software`.
pub(crate) fn adapter(software: bool) -> Result<(wgpu::Adapter, wgpu::AdapterInfo), Fail> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| Fail::Unavailable(format!("no GPU adapter: {e}")))?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu && !software {
        return Err(Fail::Unavailable(format!(
            "the adapter {} is a software adapter",
            info.name
        )));
    }
    Ok((adapter, info))
}

/// The error scopes of a GPU setup. wgpu panics for an error that no scope catches. A failed allocation is an
/// out-of-memory error, and a driver that cannot compile a shader gives an internal error: the setup catches all of
/// them and then uses the processor.
pub(crate) struct Scopes {
    // The fields drop in this order, the reverse of the push order: wgpu panics for another order.
    validation: wgpu::ErrorScopeGuard,
    internal: wgpu::ErrorScopeGuard,
    memory: wgpu::ErrorScopeGuard,
}

impl Scopes {
    pub(crate) fn push(device: &wgpu::Device) -> Scopes {
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        Scopes {
            validation,
            internal,
            memory,
        }
    }

    /// The error of the setup, if any. The use of an object that was not made is a validation error: the cause comes
    /// first.
    pub(crate) fn pop(self) -> Option<wgpu::Error> {
        let validation = pollster::block_on(self.validation.pop());
        let internal = pollster::block_on(self.internal.pop());
        let memory = pollster::block_on(self.memory.pop());
        memory.or(internal).or(validation)
    }

    /// The end of the setup of a device with the flag `lost` (from [`lost_flag`]).
    pub(crate) fn finish(self, lost: &AtomicBool) -> Result<(), Fail> {
        match self.pop() {
            Some(e) => Err(Fail::Failed(e.to_string())),
            None if lost.load(Ordering::Relaxed) => {
                Err(Fail::Failed("the device is lost".to_string()))
            }
            None => Ok(()),
        }
    }
}

/// A flag that is `true` when the device is lost. wgpu tells it only to this callback, not to an error scope.
pub(crate) fn lost_flag(device: &wgpu::Device) -> Arc<AtomicBool> {
    let lost = Arc::<AtomicBool>::default();
    let flag = lost.clone();
    device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::Relaxed));
    lost
}

/// Waits for the GPU. wgpu 30 gives an error only for a timeout: for a lost device (a driver reset on Vulkan) it
/// panics. The panic becomes an error of the call.
pub(crate) fn wait(device: &wgpu::Device, poll: wgpu::PollType) -> std::io::Result<()> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| device.poll(poll))) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(lost(&e)),
        Err(panic) => {
            let text = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("wgpu panicked");
            Err(lost(&text))
        }
    }
}

/// The error of a GPU that stopped during a call (driver reset, eGPU removed): an error of the call, not a panic of
/// the process.
pub(crate) fn lost(e: &dyn std::fmt::Display) -> std::io::Error {
    std::io::Error::other(format!("the GPU stopped: {e}"))
}
