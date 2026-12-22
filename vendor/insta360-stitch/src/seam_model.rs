//! The seam flow of a video from a neural network in an ONNX file (see `docs/seam-model.md`): the network of this
//! project ([`SeamModel::builtin`]) or a file of the user. This module has the steps that Insta360 Studio does around
//! its network:
//!
//! - The network gets the grey strip of each lens and a mask of each lens at 64 x 544 pixels (columns x rows).
//! - It gives two flows of 16 x 136 cells: `flow_f` (lens 0 to lens 1) and `flow_b` (lens 1 to lens 0).
//! - [`process`] makes the two flows agree, limits them near the nadir and scales them to strip pixels.
//! - A bilinear resize gives the flows of the 60 x 1080 strip. From there, the steps are those of the DIS flow
//!   (see `seamflow`), with a wider belt for the map update.
//!
//! The resizes are those of OpenCV, because the masks and the flows depend on their rounding.

use std::collections::BTreeSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::OnceLock;

use tract_core::internal::{ensure, TractErrorContext as Context};
use tract_onnx::pb;
use tract_onnx::prelude::*;

use crate::error::{invalid, Result};

/// The size of the strips and the masks that the network gets (columns, rows).
pub(crate) const AI_W: usize = 64;
pub(crate) const AI_H: usize = 544;
/// The size of the flows that the network gives.
pub(crate) const RAW_W: usize = 16;
pub(crate) const RAW_H: usize = 136;
/// The size of the seam strip (see `seamflow`).
const COLS: usize = 60;
const ROWS: usize = 1080;

/// One flow of the network: u (columns, across the seam) and v (rows, along the seam), `RAW_W` x `RAW_H` each.
pub(crate) type Raw = (Vec<f32>, Vec<f32>);

/// The inputs of the network (name, channels): `[1, channels, AI_H, AI_W]`, float32.
const INPUTS: [(&str, usize); 4] = [("input_0", 3), ("input_1", 3), ("mask_0", 1), ("mask_1", 1)];
/// The outputs of the network: `[1, 2, RAW_H, RAW_W]`, float32, channel 0 is u and channel 1 is v.
const OUTPUTS: [&str; 2] = ["flow_f", "flow_b"];
/// An output value of the network must be smaller than this (a real flow is some cells).
const MAX_VALUE: f32 = 1e6;

/// A network for the seam flow of a video: the network of this project ([`SeamModel::builtin`]) or an ONNX file of the
/// user ([`SeamModel::open`]). `docs/seam-model.md` has the contract of the file. Give it to
/// [`crate::FrameStitcher::with_seam_model`]. A clone is cheap: it shares the network. Thus one file can serve several
/// stitchers.
#[derive(Clone)]
pub struct SeamModel {
    plan: Arc<TypedRunnableModel>,
}

// The stitcher of a video makes the flows of several frames at the same time.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<SeamModel>();
};

impl std::fmt::Debug for SeamModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SeamModel")
    }
}

impl SeamModel {
    /// Reads and checks the ONNX file at `path`. The file must have all its data in it, the four inputs and the
    /// two outputs of the contract by name, and their sizes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// The network of this project (0.8 MB, in the library). It was trained only on clips of an X5 of the project
    /// owner and on synthetic pairs from them (see `docs/seam-model.md`). The first call reads it; later calls share
    /// it.
    pub fn builtin() -> Self {
        static BUILTIN: OnceLock<SeamModel> = OnceLock::new();
        BUILTIN
            .get_or_init(|| {
                Self::from_bytes(include_bytes!("../models/seamnet-d.onnx"))
                    .expect("the built-in seam model is a valid file")
            })
            .clone()
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        guarded(|| load(bytes)).map(|plan| SeamModel { plan })
    }

    /// Runs the network on the strips and the masks of the two lenses (`AI_W` x `AI_H`, 8 bits). The result is
    /// `flow_f` and `flow_b`. A value that is not finite is an error: it must not go into the maps of a frame.
    pub(crate) fn run(&self, strips: [&[u8]; 2], masks: [&[u8]; 2]) -> Result<[Raw; 2]> {
        let tensor = |channels: usize, data: &[u8], divisor: f32| -> TractResult<TValue> {
            let plane: Vec<f32> = data.iter().map(|&v| f32::from(v) / divisor).collect();
            let shape = [1, channels, AI_H, AI_W];
            Ok(Tensor::from_shape(&shape, &plane.repeat(channels))?.into())
        };
        let flows = guarded(|| {
            let out = self.plan.run(tvec!(
                tensor(3, strips[0], 1.0)?,
                tensor(3, strips[1], 1.0)?,
                tensor(1, masks[0], 255.0)?,
                tensor(1, masks[1], 255.0)?,
            ))?;
            let flow = |t: &TValue| -> TractResult<Raw> {
                let values = t.try_as_plain_ram()?.as_slice::<f32>()?;
                ensure!(
                    values.len() == 2 * RAW_W * RAW_H,
                    "an output has a wrong size"
                );
                let (u, v) = values.split_at(RAW_W * RAW_H);
                Ok((u.to_vec(), v.to_vec()))
            };
            Ok([flow(&out[0])?, flow(&out[1])?])
        })?;
        // A flow is some cells. A very large value can become infinite in the steps that follow.
        let usable = |f: &Raw| f.0.iter().chain(&f.1).all(|v| v.abs() < MAX_VALUE);
        if !flows.iter().all(usable) {
            return invalid("the seam model gave a value that is not a number or is too large");
        }
        Ok(flows)
    }
}

/// Runs `f` of the ONNX library. The file is from the user, and the library can panic on a wrong file: a panic
/// becomes an error.
fn guarded<T>(f: impl FnOnce() -> TractResult<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => invalid(format!("the seam model: {error:#}")),
        Err(_) => invalid("the seam model: the ONNX library stopped on this file"),
    }
}

/// True if `test` is true for a tensor of `graph`, or of a graph in it.
fn any_tensor(graph: &pb::GraphProto, test: &dyn Fn(&pb::TensorProto) -> bool) -> bool {
    graph.initializer.iter().any(test)
        || graph.node.iter().flat_map(|n| &n.attribute).any(|a| {
            a.t.iter().chain(&a.tensors).any(test)
                || a.g.iter().chain(&a.graphs).any(|g| any_tensor(g, test))
        })
}

/// Checks the declared type and size of an input or an output: float32, and each dimension that is a number is
/// the one of `shape`. A dimension with a name is permitted.
fn check_declared(value: &pb::ValueInfoProto, shape: [usize; 4]) -> TractResult<()> {
    let Some(pb::type_proto::Value::TensorType(tensor)) =
        value.r#type.as_ref().and_then(|t| t.value.as_ref())
    else {
        return Ok(());
    };
    let name = &value.name;
    ensure!(
        tensor.elem_type == pb::tensor_proto::DataType::Float as i32,
        "{name} must be float32"
    );
    if let Some(declared) = &tensor.shape {
        let dims: Vec<Option<i64>> = declared
            .dim
            .iter()
            .map(|d| match d.value {
                Some(pb::tensor_shape_proto::dimension::Value::DimValue(v)) => Some(v),
                _ => None,
            })
            .collect();
        let fits = dims.len() == 4
            && dims
                .iter()
                .zip(shape)
                .all(|(d, want)| d.is_none_or(|d| d == want as i64));
        ensure!(fits, "{name} must have the shape {shape:?}");
    }
    Ok(())
}

/// Makes the network of an ONNX file, with all the checks of [`SeamModel::open`].
fn load(mut bytes: &[u8]) -> TractResult<Arc<TypedRunnableModel>> {
    let file_len = bytes.len();
    let onnx = tract_onnx::onnx();
    let proto = onnx
        .proto_model_for_read(&mut bytes)
        .context("the file is not an ONNX model")?;
    let graph = proto.graph.as_ref().context("the file has no graph")?;
    let external = |t: &pb::TensorProto| !t.external_data.is_empty() || t.data_location == Some(1);
    ensure!(
        !any_tensor(graph, &external),
        "the file has external data; put all the data in the one file"
    );
    // The ONNX library does not compare the size of a tensor with its data. An element is one byte of the file or
    // more.
    // shortcut: stops only the large tensors that the file declares; operators on constants (ConstantOfShape, Range,
    // Expand, Tile) can still use GBs of memory at load. Add a limit per operator if the slot takes files from other
    // people.
    let too_large = |t: &pb::TensorProto| {
        let elements = t
            .dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?));
        elements.is_none_or(|n| n > file_len)
    };
    ensure!(
        !any_tensor(graph, &too_large),
        "a tensor of the file has more elements than the file has bytes"
    );
    // An initializer can also be in the input list: it is a constant, not an input.
    let constants: BTreeSet<&str> = graph.initializer.iter().map(|t| &*t.name).collect();
    let inputs: Vec<&pb::ValueInfoProto> = graph
        .input
        .iter()
        .filter(|i| !constants.contains(&*i.name))
        .collect();
    let names = |values: &[&pb::ValueInfoProto]| -> BTreeSet<String> {
        values.iter().map(|v| v.name.clone()).collect()
    };
    let want =
        |names: &[&str]| -> BTreeSet<String> { names.iter().map(|n| n.to_string()).collect() };
    let outputs: Vec<&pb::ValueInfoProto> = graph.output.iter().collect();
    ensure!(
        inputs.len() == INPUTS.len() && names(&inputs) == want(&INPUTS.map(|i| i.0)),
        "the inputs must be input_0, input_1, mask_0 and mask_1, not {:?}",
        inputs.iter().map(|i| &i.name).collect::<Vec<_>>()
    );
    ensure!(
        outputs.len() == OUTPUTS.len() && names(&outputs) == want(&OUTPUTS),
        "the outputs must be flow_f and flow_b, not {:?}",
        outputs.iter().map(|o| &o.name).collect::<Vec<_>>()
    );
    for (name, channels) in INPUTS {
        let input = inputs.iter().find(|i| i.name == name).context("input")?;
        check_declared(input, [1, channels, AI_H, AI_W])?;
    }
    let mut model = onnx.model_for_proto_model(&proto)?;
    model.set_input_names(INPUTS.map(|i| i.0))?;
    for (i, (_, channels)) in INPUTS.iter().enumerate() {
        model.set_input_fact(i, f32::fact([1, *channels, AI_H, AI_W]).into())?;
    }
    model.select_outputs_by_name(OUTPUTS)?;
    let model = model.into_typed()?;
    for (i, name) in OUTPUTS.iter().enumerate() {
        let fact = model.output_fact(i)?;
        ensure!(
            fact.datum_type == f32::datum_type()
                && fact.shape.as_concrete() == Some(&[1, 2, RAW_H, RAW_W]),
            "{name} must be float32 with the shape {:?}, not {fact:?}",
            [1, 2, RAW_H, RAW_W]
        );
    }
    model.into_optimized()?.into_runnable()
}

/// OpenCV `computeResizeAreaTab`: (destination index, source index, weight) for one axis.
fn area_table(ssize: usize, dsize: usize) -> Vec<(usize, usize, f32)> {
    let scale = 1.0 / (dsize as f64 / ssize as f64);
    let mut table = Vec::new();
    for d in 0..dsize {
        let start = d as f64 * scale;
        let end = start + scale;
        let cell = scale.min(ssize as f64 - start);
        let s2 = (end.floor() as usize).min(ssize - 1);
        let s1 = (start.ceil() as usize).min(s2);
        if s1 as f64 - start > 1e-3 {
            table.push((d, s1 - 1, ((s1 as f64 - start) / cell) as f32));
        }
        for s in s1..s2 {
            table.push((d, s, (1.0 / cell) as f32));
        }
        if end - s2 as f64 > 1e-3 {
            let part = (end - s2 as f64).min(1.0).min(cell);
            table.push((d, s2, (part / cell) as f32));
        }
    }
    table
}

/// OpenCV `resize` with INTER_AREA of an 8-bit image to a smaller size that is not a whole fraction: each pixel is
/// the mean of its source area, in float, rounded to the nearest even value.
pub(crate) fn resize_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let (columns, rows) = (area_table(sw, dw), area_table(sh, dh));
    let mut sum = vec![0f32; dw * dh];
    let mut line = vec![0f32; dw];
    for &(dy, sy, beta) in &rows {
        line.fill(0.0);
        for &(dx, sx, alpha) in &columns {
            line[dx] += f32::from(src[sy * sw + sx]) * alpha;
        }
        for (s, v) in sum[dy * dw..(dy + 1) * dw].iter_mut().zip(&line) {
            *s += beta * v;
        }
    }
    sum.iter()
        .map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8)
        .collect()
}

/// OpenCV's bilinear resize, one axis: for each destination index, the two source indexes and the weight of the
/// second one. On the columns (`reset`), OpenCV gives a position outside the image the weight 0. On the rows, it
/// keeps the weight and uses the nearest row two times.
fn linear_table(ssize: usize, dsize: usize, reset: bool) -> Vec<(usize, usize, f32)> {
    let scale = 1.0 / (dsize as f64 / ssize as f64);
    let last = ssize as isize - 1;
    (0..dsize)
        .map(|d| {
            let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut s = f.floor() as isize;
            f -= s as f32;
            if reset && s < 0 {
                (f, s) = (0.0, 0);
            }
            if reset && s >= last {
                (f, s) = (0.0, last);
            }
            (
                s.clamp(0, last) as usize,
                (s + 1).clamp(0, last) as usize,
                f,
            )
        })
        .collect()
}

/// OpenCV `resize` with INTER_LINEAR of an 8-bit image: fixed point with 11-bit weights, bit exact.
pub(crate) fn resize_linear_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let weight = |f: f32| (f * 2048.0).round_ties_even() as i32;
    let columns = linear_table(sw, dw, true);
    let line = |y: usize| -> Vec<i32> {
        columns
            .iter()
            .map(|&(x0, x1, f)| {
                i32::from(src[y * sw + x0]) * weight(1.0 - f)
                    + i32::from(src[y * sw + x1]) * weight(f)
            })
            .collect()
    };
    linear_table(sh, dh, false)
        .iter()
        .flat_map(|&(y0, y1, f)| {
            let (b0, b1) = (weight(1.0 - f), weight(f));
            line(y0).into_iter().zip(line(y1)).map(move |(s0, s1)| {
                ((((b0 * (s0 >> 4)) >> 16) + ((b1 * (s1 >> 4)) >> 16) + 2) >> 2) as u8
            })
        })
        .collect()
}

/// OpenCV `resize` with INTER_LINEAR of a float image.
pub(crate) fn resize_linear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let columns = linear_table(sw, dw, true);
    let line = |y: usize| -> Vec<f32> {
        columns
            .iter()
            .map(|&(x0, x1, f)| src[y * sw + x0] * (1.0 - f) + src[y * sw + x1] * f)
            .collect()
    };
    linear_table(sh, dh, false)
        .iter()
        .flat_map(|&(y0, y1, f)| {
            line(y0)
                .into_iter()
                .zip(line(y1))
                .map(move |(s0, s1)| s0 * (1.0 - f) + s1 * f)
        })
        .collect()
}

/// The rows near the nadir where Studio limits the flow: the first and the last 17 % (`calcMaxFlowForAIflow`).
fn limited(row: usize) -> bool {
    row < (0.17f32 * RAW_H as f32) as usize || row >= (0.83f32 * RAW_H as f32) as usize
}

/// `calcMaxFlowForAIflow`: the flow limit of each row of the network flow, in its cells. In the rows near the
/// nadir, it is 0.45 of the width that the two masks (`AI_W` x `AI_H`) share. The other rows have no limit (the
/// width of the flow).
pub(crate) fn max_flow(masks: [&[u8]; 2]) -> Vec<f32> {
    (0..RAW_H)
        .map(|i| {
            if !limited(i) {
                return RAW_W as f32;
            }
            let row = |m: &[u8]| -> Vec<u8> { m[4 * i * AI_W..(4 * i + 1) * AI_W].to_vec() };
            let first = row(masks[1]).iter().position(|&v| v != 0).unwrap_or(0);
            let last = row(masks[0])
                .iter()
                .rposition(|&v| v != 0)
                .unwrap_or(AI_W - 1);
            let width = ((last as i32 - first as i32) as f32 + 1.0).max(0.0);
            (RAW_W as f32 / AI_W as f32) * 0.45 * width
        })
        .collect()
}

/// The mask value from which a lens sees a flow cell.
const SEEN: u8 = 192;
/// The u range where a flow is valid: `-T_LO..=T_HI` for `flow_f`, `-T_HI..=T_LO` for `flow_b`. Studio calculates
/// them from the width of the flow. `T_HI` is its formula: a small quantity less than 1 (0.999945).
const T_LO: f32 = 12.0;
const T_HI: f32 = RAW_W as f32 / AI_W as f32 * 1.4814 / (400.0 / ROWS as f32);
/// Two flows with the same sign are wrong from this size.
const T_SAME: f32 = 1.0;

/// The steps of Studio on the two flows of the network, in place (`UpdateLeftRightFlows`, `calcPureAIFlow`). `a` is
/// `flow_f`, `b` is `flow_b`: the same parallax has opposite signs in them. `masks` are the masks that the network
/// got, `max` is from [`max_flow`]. The result is in strip pixels.
pub(crate) fn process(a: &mut Raw, b: &mut Raw, masks: [&[u8]; 2], max: &[f32]) {
    // The larger of the two flows wins, in u only.
    for (au, bu) in a.0.iter_mut().zip(&mut b.0) {
        *au = if *au >= 0.0 {
            au.max(-*bu)
        } else {
            au.min(-*bu)
        };
        *bu = if *bu >= 0.0 {
            bu.max(-*au)
        } else {
            bu.min(-*au)
        };
    }
    for k in 0..RAW_W * RAW_H {
        let (r, c) = (k / RAW_W, k % RAW_W);
        let m = masks.map(|m| m[4 * r * AI_W + 4 * c]);
        if m[0] < SEEN || m[1] < SEEN {
            // Only one lens sees the cell: the other flow is its opposite.
            if m[0] <= SEEN && SEEN < m[1] {
                (a.0[k], a.1[k]) = (-b.0[k], -b.1[k]);
            }
            if m[1] <= SEEN && SEEN < m[0] {
                (b.0[k], b.1[k]) = (-a.0[k], -a.1[k]);
            }
        } else {
            let (au, bu) = (a.0[k], b.0[k]);
            let valid_a = (-T_LO..=T_HI).contains(&au);
            let valid_b = (-T_HI..=T_LO).contains(&bu);
            if valid_a && ((au < -T_SAME && bu < -T_SAME) || bu.abs() < au.abs()) {
                b.0[k] = -au;
            }
            let bu = b.0[k];
            if valid_b && ((au > T_SAME && bu > T_SAME) || au.abs() < bu.abs()) {
                a.0[k] = -bu;
            }
        }
        let row = r as f32;
        if row < 0.17 * RAW_H as f32 + 1.0 || row > 0.83 * RAW_H as f32 - 1.0 {
            if a.0[k] <= -max[r] {
                a.0[k] = -max[r];
            }
            if max[r] <= b.0[k] {
                b.0[k] = max[r];
            }
        }
        for f in [&mut *a, &mut *b] {
            f.0[k] *= COLS as f32 / RAW_W as f32;
            f.1[k] *= ROWS as f32 / RAW_H as f32;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    macro_rules! fixture {
        ($name:literal) => {
            include_bytes!(concat!(
                "../../../tests/fixtures/seam-model/",
                $name,
                ".onnx"
            ))
        };
    }

    /// The network of `scripts/seam-model-fixtures.py`: `flow_f` = (0.01 x strip 0, 0.5 x mask 1) and `flow_b` =
    /// (-0.02 x strip 1, 0.25 x mask 0), each the mean of a block of 4 x 4 pixels.
    pub(crate) fn fixture_model() -> SeamModel {
        SeamModel::from_bytes(fixture!("ok")).unwrap()
    }

    #[test]
    fn the_builtin_model_loads_one_time_and_gives_finite_flows() {
        let model = SeamModel::builtin();
        assert!(Arc::ptr_eq(&model.plan, &SeamModel::builtin().plan));
        // A texture, and the same texture 3 columns to the side in the other lens.
        let strip = |shift: usize| -> Vec<u8> {
            (0..AI_W * AI_H)
                .map(|k| (((k % AI_W + shift) * 37 + (k / AI_W) * 11) % 251) as u8)
                .collect()
        };
        let (a, b, mask) = (strip(0), strip(3), vec![255u8; AI_W * AI_H]);
        let flows = model.run([&a, &b], [&mask, &mask]).unwrap();
        for (u, v) in &flows {
            assert_eq!((u.len(), v.len()), (RAW_W * RAW_H, RAW_W * RAW_H));
            assert!(u.iter().chain(v).all(|x| x.is_finite()));
        }
    }

    #[test]
    fn the_model_gets_each_tensor_by_its_name_and_gives_u_then_v() {
        // Each input is different along the rows and the columns: a swap or a transposed layout gives other values.
        let image = |f: fn(usize, usize) -> usize| -> Vec<u8> {
            (0..AI_W * AI_H)
                .map(|k| f(k % AI_W, k / AI_W) as u8)
                .collect()
        };
        let strips = [image(|_, y| y * 255 / 543), image(|x, _| 2 * x + 100)];
        let masks = [
            image(|x, _| if x < 30 { 255 } else { 0 }),
            image(|_, y| if y < 181 { 255 } else { 51 }),
        ];
        let [f, b] = fixture_model()
            .run([&strips[0], &strips[1]], [&masks[0], &masks[1]])
            .unwrap();
        let block = |image: &[u8], k: usize| -> f32 {
            let (r, c) = (k / RAW_W, k % RAW_W);
            (0..16)
                .map(|n| f32::from(image[(4 * r + n / 4) * AI_W + 4 * c + n % 4]))
                .sum::<f32>()
                / 16.0
        };
        for k in 0..RAW_W * RAW_H {
            let want = [
                0.01 * block(&strips[0], k),
                0.5 * block(&masks[1], k) / 255.0,
                -0.02 * block(&strips[1], k),
                0.25 * block(&masks[0], k) / 255.0,
            ];
            for (got, want) in [f.0[k], f.1[k], b.0[k], b.1[k]].iter().zip(want) {
                assert!((got - want).abs() < 1e-3, "cell {k}: {got} and not {want}");
            }
        }
    }

    fn load_error(bytes: &[u8]) -> String {
        SeamModel::from_bytes(bytes).unwrap_err().to_string()
    }

    #[test]
    fn a_file_without_an_input_name_of_the_contract_is_an_error() {
        let error = load_error(fixture!("missing-name"));
        assert!(error.contains("the inputs must be input_0, input_1, mask_0 and mask_1"));
        assert!(error.contains("mask1"), "{error}");
    }

    #[test]
    fn a_file_with_one_more_input_is_an_error() {
        let error = load_error(fixture!("extra-input"));
        assert!(
            error.contains("the inputs must be") && error.contains("extra"),
            "{error}"
        );
    }

    #[test]
    fn a_file_with_a_different_size_is_an_error() {
        let error = load_error(fixture!("wrong-shape"));
        assert!(
            error.contains("input_0 must have the shape [1, 3, 544, 64]"),
            "{error}"
        );
        let error = load_error(fixture!("wrong-output"));
        assert!(
            error.contains("flow_f must be float32 with the shape [1, 2, 136, 16]"),
            "{error}"
        );
    }

    #[test]
    fn a_file_with_a_type_that_is_not_float32_is_an_error() {
        let error = load_error(fixture!("wrong-type"));
        assert!(error.contains("input_0 must be float32"), "{error}");
    }

    #[test]
    fn a_file_with_external_data_is_an_error() {
        let error = load_error(fixture!("external-data"));
        assert!(
            error.contains("put all the data in the one file"),
            "{error}"
        );
    }

    #[test]
    fn a_tensor_with_more_elements_than_the_file_has_bytes_is_an_error() {
        let error = load_error(fixture!("huge-tensor"));
        assert!(error.contains("more elements than the file"), "{error}");
    }

    #[test]
    fn an_initializer_in_the_input_list_is_not_an_input() {
        let model = SeamModel::from_bytes(fixture!("initializer-inputs")).unwrap();
        assert_eq!(flows_of(&model), flows_of(&fixture_model()));
    }

    #[test]
    fn a_file_with_a_named_batch_dimension_is_used_with_batch_1() {
        let model = SeamModel::from_bytes(fixture!("named-dims")).unwrap();
        assert_eq!(flows_of(&model), flows_of(&fixture_model()));
    }

    #[test]
    fn a_clone_of_a_model_shares_the_network() {
        let model = fixture_model();
        let clone = model.clone();
        assert!(Arc::ptr_eq(&model.plan, &clone.plan));
        assert_eq!(flows_of(&clone), flows_of(&model));
    }

    /// The flows of a network for strips and masks that change along the rows and the columns.
    fn flows_of(model: &SeamModel) -> [Raw; 2] {
        let image = |f: fn(usize) -> u8| -> Vec<u8> { (0..AI_W * AI_H).map(f).collect() };
        let (strip, mask) = (
            image(|k| (k * 7 % 251) as u8),
            image(|k| (k / 61 % 2 * 255) as u8),
        );
        model.run([&strip, &strip], [&mask, &mask]).unwrap()
    }

    #[test]
    fn a_panic_of_the_onnx_library_is_an_error() {
        let error = guarded::<()>(|| panic!("a wrong file")).unwrap_err();
        assert!(error.to_string().contains("the ONNX library stopped"));
    }

    #[test]
    fn a_file_that_is_not_onnx_is_an_error() {
        for bytes in [&b"not a model"[..], &[], &[0xff; 64]] {
            let error = load_error(bytes);
            assert!(
                error.starts_with("invalid argument: the seam model: "),
                "{error}"
            );
        }
        assert!(matches!(
            SeamModel::open("no-such-file.onnx"),
            Err(crate::Error::Io(_))
        ));
    }

    /// A network that divides by 0.
    pub(crate) fn nan_model() -> SeamModel {
        SeamModel::from_bytes(fixture!("nan")).unwrap()
    }

    #[test]
    fn a_value_that_is_not_a_number_is_an_error() {
        let model = nan_model();
        let image = vec![0u8; AI_W * AI_H];
        let error = model
            .run([&image, &image], [&image, &image])
            .unwrap_err()
            .to_string();
        assert!(error.contains("a value that is not a number"), "{error}");
        // 1e30 for each grey level: finite, but not a flow.
        let model = SeamModel::from_bytes(fixture!("large")).unwrap();
        let white = vec![255u8; AI_W * AI_H];
        let error = model.run([&white, &white], [&image, &image]).unwrap_err();
        assert!(error.to_string().contains("is too large"), "{error}");
    }

    /// The numbers of `scripts/seam-model-fixtures.py` from OpenCV.
    fn opencv(name: &str) -> &'static str {
        include_str!("../../../tests/fixtures/seam-model/opencv.txt")
            .lines()
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(' '))
            .unwrap()
    }

    fn fnv1a64(data: &[u8]) -> String {
        let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        format!("{hash:016x}")
    }

    #[test]
    fn the_area_resize_is_the_one_of_opencv() {
        let render: Vec<u8> = (0..180 * 3240u64)
            .map(|k| {
                let (x, y) = (k % 180, k / 180);
                ((x * x * 7 + y * 13 + (x * y) % 251 + (y * y) / 17) % 256) as u8
            })
            .collect();
        let area = resize_area(&render, 180, 3240, AI_W, AI_H);
        assert_eq!(fnv1a64(&area), opencv("area"));
    }

    #[test]
    fn the_mask_resize_is_the_one_of_opencv() {
        let mask: Vec<u8> = (0..COLS * ROWS)
            .map(|k| {
                let (x, y) = (k % COLS, k / COLS);
                if (x + y / 40) % 23 < 15 && x >= 3 {
                    255
                } else {
                    0
                }
            })
            .collect();
        let small = resize_linear_u8(&mask, COLS, ROWS, AI_W, AI_H);
        assert_eq!(fnv1a64(&small), opencv("mask"));
        // The mask has values between 0 and 255 at the borders: the rules of `process` depend on them.
        assert!(small.iter().any(|&v| v != 0 && v != 255));
    }

    #[test]
    fn the_flow_resize_is_the_one_of_opencv() {
        let plane = |f: fn(usize, usize) -> f32| -> Vec<f32> {
            let raw: Vec<f32> = (0..RAW_W * RAW_H)
                .map(|k| f(k % RAW_W, k / RAW_W))
                .collect();
            resize_linear(&raw, RAW_W, RAW_H, COLS, ROWS)
        };
        let u = plane(|x, y| ((x * 31 + y * 17) % 97) as f32 / 8.0 - 6.0);
        let v = plane(|x, y| ((x * 5 + y * 3) % 29) as f32 * 0.25 - 3.5);
        // OpenCV has the two channels of a pixel one after the other. The file has each 97th value: each row has one.
        let want: Vec<f32> = opencv("flow")
            .split(' ')
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(want.len(), (2 * COLS * ROWS).div_ceil(97));
        for (n, want) in want.iter().enumerate() {
            let k = n * 97;
            let got = if k % 2 == 0 { u[k / 2] } else { v[k / 2] };
            assert!((got - want).abs() < 1e-4, "value {k}: {got} and not {want}");
        }
    }

    /// Flows with one value in each plane, and the processing with masks that are fully valid and no limit.
    fn flat(au: f32, av: f32, bu: f32, bv: f32) -> (Raw, Raw) {
        let plane = |v: f32| vec![v; RAW_W * RAW_H];
        ((plane(au), plane(av)), (plane(bu), plane(bv)))
    }

    fn processed(au: f32, bu: f32, m0: u8, m1: u8) -> ([f32; 2], [f32; 2]) {
        let (mut a, mut b) = flat(au, 0.5, bu, -0.25);
        let masks = [vec![m0; AI_W * AI_H], vec![m1; AI_W * AI_H]];
        let max = vec![RAW_W as f32; RAW_H];
        process(&mut a, &mut b, [&masks[0], &masks[1]], &max);
        // A cell in a row without a limit, back in cells of the network flow.
        let k = 60 * RAW_W + 7;
        let (su, sv) = (COLS as f32 / RAW_W as f32, ROWS as f32 / RAW_H as f32);
        ([a.0[k] / su, a.1[k] / sv], [b.0[k] / su, b.1[k] / sv])
    }

    #[test]
    fn the_mask_rule_reads_the_mask_at_the_first_pixel_of_each_cell() {
        // Lens 0 does not see only pixel (40, 12): the first pixel of cell (row 10, column 3).
        let (mut a, mut b) = flat(-3.0, 0.5, 2.0, -0.25);
        let mut m0 = vec![255u8; AI_W * AI_H];
        m0[4 * 10 * AI_W + 4 * 3] = 191;
        // A pixel of cell (row 20, column 5) that is not its first pixel: the cell does not change.
        m0[(4 * 20 + 2) * AI_W + 4 * 5 + 1] = 191;
        let m1 = vec![255u8; AI_W * AI_H];
        process(&mut a, &mut b, [&m0, &m1], &vec![RAW_W as f32; RAW_H]);
        let sv = ROWS as f32 / RAW_H as f32;
        // In the cell, flow_f takes the opposite of flow_b: v = 0.25. The other cells keep v = 0.5.
        assert_eq!(a.1[10 * RAW_W + 3] / sv, 0.25);
        assert_eq!(a.1[3 * RAW_W + 10] / sv, 0.5);
        assert_eq!(a.1[10 * RAW_W + 4] / sv, 0.5);
        assert_eq!(a.1[20 * RAW_W + 5] / sv, 0.5);
    }

    #[test]
    fn the_left_right_update_takes_the_larger_flow() {
        // Outside the valid ranges, only the left/right update changes the flows.
        // a = max(20, -(-30)) = 30, then b = min(-30, -30) = -30.
        assert_eq!(
            processed(20.0, -30.0, 255, 255),
            ([30.0, 0.5], [-30.0, -0.25])
        );
        // a = min(-20, -15) = -20, then b = max(15, 20) = 20.
        assert_eq!(
            processed(-20.0, 15.0, 255, 255),
            ([-20.0, 0.5], [20.0, -0.25])
        );
        // a = max(20, -14) = 20; b = max(14, -20) = 14: the same sign stays.
        assert_eq!(
            processed(20.0, 14.0, 255, 255),
            ([20.0, 0.5], [14.0, -0.25])
        );
    }

    #[test]
    fn a_cell_that_one_lens_does_not_see_takes_the_flow_of_the_other_lens() {
        // After the left/right update the flows are a = -3, b = 3. Lens 0 does not see the cell: a = -b, u and v.
        assert_eq!(processed(-3.0, 2.0, 191, 255), ([-3.0, 0.25], [3.0, -0.25]));
        // Lens 1 does not see it: b = -a.
        assert_eq!(processed(-3.0, 2.0, 255, 191), ([-3.0, 0.5], [3.0, -0.5]));
        // No lens sees it: no change. 192 is "seen" for the first test and "not seen" for the copy.
        assert_eq!(processed(-3.0, 2.0, 191, 191), ([-3.0, 0.5], [3.0, -0.25]));
        assert_eq!(processed(-3.0, 2.0, 191, 192), ([-3.0, 0.5], [3.0, -0.25]));
        assert_eq!(processed(-3.0, 2.0, 191, 193), ([-3.0, 0.25], [3.0, -0.25]));
    }

    #[test]
    fn the_symmetry_rule_copies_a_valid_flow() {
        // The left/right update makes most pairs symmetric. A pair with the same sign stays: a = -5, b = -2.
        // a is valid (-12..=0.999945) and both are less than -1: b = 5. Then b is not smaller than a: a stays.
        assert_eq!(processed(-5.0, -2.0, 255, 255).0[0], -5.0);
        assert_eq!(processed(-5.0, -2.0, 255, 255).1[0], 5.0);
        // a = 3, b = 5: a is not valid (more than 1), b is valid and both are more than 1: a = -5.
        assert_eq!(processed(3.0, 5.0, 255, 255), ([-5.0, 0.5], [5.0, -0.25]));
        // a = -13 is not valid and b = -2 is not valid (less than -1): no change.
        assert_eq!(
            processed(-13.0, -2.0, 255, 255),
            ([-13.0, 0.5], [-2.0, -0.25])
        );
        // The ends of the valid ranges: -12 and 0.999945 for a, 12 for b.
        assert_eq!(processed(-12.0, -2.0, 255, 255).1[0], 12.0);
        assert_eq!(processed(-12.5, -2.0, 255, 255).1[0], -2.0);
        assert_eq!(processed(0.96875, 0.5, 255, 255).1[0], -0.96875);
        assert_eq!(processed(1.0, 0.5, 255, 255).1[0], 0.5);
        assert_eq!(processed(1.125, 0.5, 255, 255).1[0], 0.5);
        // -0.999945 for b: a = -0.5 is smaller than b = -0.96875, thus a = 0.96875. b = -1 is not valid.
        assert_eq!(processed(-0.5, -0.96875, 255, 255).0[0], 0.96875);
        assert_eq!(processed(-0.5, -1.0, 255, 255).0[0], -0.5);
        // The same sign from 1: a = -2 is smaller than b = -5, but both are less than -1, thus b = 2.
        assert_eq!(processed(-2.0, -5.0, 255, 255).1[0], 2.0);
        assert_eq!(processed(-1.0, -5.0, 255, 255).1[0], -5.0);
        assert_eq!(processed(2.0, 12.0, 255, 255).0[0], -12.0);
        assert_eq!(processed(2.0, 12.5, 255, 255).0[0], 2.0);
        // a = 0.5, b = 0.25: a is valid and b is smaller: b = -0.5. The v values do not change.
        assert_eq!(processed(0.5, 0.25, 255, 255), ([0.5, 0.5], [-0.5, -0.25]));
    }

    #[test]
    fn the_first_and_last_rows_have_a_flow_limit() {
        let (mut a, mut b) = flat(-8.0, 0.0, 8.0, 0.0);
        let masks = [vec![255u8; AI_W * AI_H], vec![255u8; AI_W * AI_H]];
        let max = vec![2.0; RAW_H];
        process(&mut a, &mut b, [&masks[0], &masks[1]], &max);
        let scale = COLS as f32 / RAW_W as f32;
        for r in 0..RAW_H {
            let want = if r <= 24 || r >= 112 { 2.0 } else { 8.0 };
            assert_eq!(a.0[r * RAW_W + 3] / scale, -want, "row {r}");
            assert_eq!(b.0[r * RAW_W + 3] / scale, want, "row {r}");
        }
        // The limit is on one side only: a positive `flow_f` and a negative `flow_b` stay.
        let (mut a, mut b) = flat(20.0, 0.0, -20.0, 0.0);
        process(&mut a, &mut b, [&masks[0], &masks[1]], &max);
        assert_eq!((a.0[0] / scale, b.0[0] / scale), (20.0, -20.0));
    }

    #[test]
    fn the_flow_limit_is_0_45_of_the_width_that_the_two_masks_share() {
        // Lens 0 sees the columns 0..=45, lens 1 the columns 20..=63: they share 26 columns.
        let mask = |from: usize, to: usize| -> Vec<u8> {
            (0..AI_W * AI_H)
                .map(|k| u8::from((from..=to).contains(&(k % AI_W))) * 255)
                .collect()
        };
        let (m0, mut m1) = (mask(0, 45), mask(20, 63));
        // In row 2, lens 1 sees nothing: the width is from column 0.
        m1[4 * 2 * AI_W..(4 * 2 + 1) * AI_W].fill(0);
        let max = max_flow([&m0, &m1]);
        assert_eq!(max.len(), RAW_H);
        assert_eq!(max[0], 0.25 * 0.45 * 26.0);
        assert_eq!(max[2], 0.25 * 0.45 * 46.0);
        assert_eq!(max[22], 0.25 * 0.45 * 26.0);
        assert_eq!((max[23], max[111]), (16.0, 16.0));
        assert_eq!(max[112], 0.25 * 0.45 * 26.0);
        // Masks that share no column give the limit 0.
        assert_eq!(max_flow([&mask(0, 9), &mask(30, 63)])[0], 0.0);
    }

    #[test]
    fn the_flow_is_scaled_to_strip_pixels() {
        let (mut a, mut b) = flat(-2.0, 1.0, 2.0, -1.0);
        let masks = [vec![255u8; AI_W * AI_H], vec![255u8; AI_W * AI_H]];
        process(&mut a, &mut b, [&masks[0], &masks[1]], &vec![16.0; RAW_H]);
        assert_eq!((a.0[900], a.1[900]), (-2.0 * 3.75, 1080.0 / 136.0));
        assert_eq!((b.0[900], b.1[900]), (2.0 * 3.75, -1080.0 / 136.0));
    }
}
