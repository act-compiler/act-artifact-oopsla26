use egg::{EGraph, Id, Language};
use itertools::Itertools;
use std::collections::HashSet;

use crate::ir::dtype::Dtype;
use crate::ir::egraph::{TensorInfo, TensorOp};

/// precond_*(): Return if the rewrite should be applied.
/// metadata_*(): Return a list of metadata strings to use for RHS enodes
/// set_shapes_*(): Set the TensorInfo for each RHS eclass

pub fn precond_0(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 5);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let i = lhs_metadata[0].shape[0] / 16;
    if (i % 2 != 0) || (i < 2) {
        return false;
    }
    if lhs_metadata[0].shape != vec![i * 16, 16] || lhs_metadata[0].dtype != Dtype::I32 {
        return false;
    }
    if lhs_metadata[1].shape != vec![16, 16] || lhs_metadata[1].dtype != Dtype::I32 {
        return false;
    }
    if lhs_metadata[2] != (TensorInfo { shape: vec![i * 16, 16], dtype: Dtype::I32, is_const: false, }) {
        return false;
    }
    if lhs_metadata[3] != (TensorInfo { shape: vec![i * 16, 16], dtype: Dtype::I32, is_const: false, }) {
        return false;
    }
    if lhs_metadata[4] != (TensorInfo { shape: vec![i * 16, 16], dtype: Dtype::I32, is_const: false, }) {
        return false;
    }
    true
}

pub fn metadata_0(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 5);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let i = lhs_metadata[0].shape[0] / 16;

    // the payload slices the first dim; the rest follow the operand
    let mut rhs_metadata = vec![None; 12];
    rhs_metadata[1] = Some(format!("{}:{}", 0, (i / 2) * 16));
    rhs_metadata[5] = Some(format!("{}:{}", 0, (i / 2) * 16));
    rhs_metadata[7] = Some(format!("{}:{}", (i / 2) * 16, i * 16));
    rhs_metadata[9] = Some(format!("{}:{}", (i / 2) * 16, i * 16));
    rhs_metadata[11] = Some("1".to_string());
    rhs_metadata
}

pub fn set_shapes_0(
    egraph: &mut EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    rhs_eclasses: &Vec<Id>
) {
    assert_eq!(lhs_eclasses.len(), 5);
    assert_eq!(rhs_eclasses.len(), 12);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let i = lhs_metadata[0].shape[0] / 16;

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[6],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[7],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[8],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[9],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[10],
        TensorInfo { shape: vec![(i / 2) * 16, 16], dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[11],
        TensorInfo { shape: vec![i * 16, 16], dtype: Dtype::I32, is_const: false, });
}

pub fn precond_1(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    true
}

pub fn metadata_1(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let slice_data = match &lhs_enodes[2] {
        Some(TensorOp::OpSlice(data, _)) => data.clone(),
        _ => panic!("OpSlice should have metadata!"),
    };
    let ty = lhs_metadata[1].dtype;

    let mut rhs_metadata = vec![None; 3];
    rhs_metadata[1] = Some(slice_data);
    rhs_metadata[2] = Some(format!("{:?}", ty));
    rhs_metadata
}

pub fn set_shapes_1(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[2].shape.clone(), dtype: lhs_metadata[0].dtype, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: lhs_metadata[2].shape.clone(), dtype: lhs_metadata[1].dtype, is_const: false, });
}

pub fn precond_2(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0] != (TensorInfo { shape: vec![16, 16], dtype: Dtype::I8, is_const: false, }) {
        return false;
    }
    true
}

pub fn metadata_2(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let mut metadata = lhs_metadata[0].shape.iter().join(",");
    metadata.push_str(format!(",{:?}", lhs_metadata[0].dtype).as_str());

    let mut rhs_metadata = vec![None; 3];
    rhs_metadata[1] = Some(metadata);
    rhs_metadata
}

pub fn set_shapes_2(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1], lhs_metadata[0].clone());
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[0].clone());
}

pub fn precond_3(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].shape.len() <= 1 || lhs_metadata[0].dtype != Dtype::U8 {
        return false;
    }
    true
}

pub fn metadata_3(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let rs2_shape = &lhs_metadata[0].shape;
    let rs1_shape = rs2_shape.iter().fold(1, |acc, &x| acc * x);

    let mut rhs_metadata = vec![None; 3];
    rhs_metadata[1] = Some(rs1_shape.to_string());
    rhs_metadata[2] = Some(rs2_shape.iter().join(","));
    rhs_metadata
}

pub fn set_shapes_3(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let rs2_shape = &lhs_metadata[0].shape;
    let rs1_shape = rs2_shape.iter().fold(1, |acc, &x| acc * x);

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![rs1_shape], dtype: lhs_metadata[0].dtype, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[0].clone());
}

pub fn precond_4(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].dtype == Dtype::U8 {
        return false;
    }
    true
}

pub fn metadata_4(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 3];
    rhs_metadata
}

pub fn set_shapes_4(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype_size = lhs_metadata[0].dtype.size_in_bytes();
    let bitcvt_shape = match dtype_size {
        1 => lhs_metadata[0].shape.clone(),
        _ => {
            let mut shape = lhs_metadata[0].shape.clone();
            shape.extend(vec![dtype_size]);
            shape
        }
    };

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: bitcvt_shape, dtype: Dtype::U8, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[0].clone());
}

pub fn precond_5(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].dtype != Dtype::I8 {
        return false;
    }
    if lhs_metadata[1].dtype != Dtype::I8 {
        return false;
    }
    if lhs_metadata[2].dtype != Dtype::I8 {
        return false;
    }
    true
}

pub fn metadata_5(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let mut rhs_metadata = vec![None; 6];
    rhs_metadata[1] = Some("I32".to_string());
    rhs_metadata[3] = Some("I32".to_string());
    rhs_metadata[5] = Some("I8".to_string());
    rhs_metadata
}

pub fn set_shapes_5(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 6);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::I8, is_const: false, });
}

pub fn precond_6(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].dtype != Dtype::I32 {
        return false;
    }
    if lhs_metadata[1].dtype != Dtype::I8 {
        return false;
    }
    if lhs_metadata[2].dtype != Dtype::I32 {
        return false;
    }
    true
}

pub fn metadata_6(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 1];
    rhs_metadata
}

pub fn set_shapes_6(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
}

pub fn precond_7(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].dtype == Dtype::U8 {
        return false;
    }

    true
}

pub fn metadata_7(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 2];
    rhs_metadata
}

pub fn set_shapes_7(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1], lhs_metadata[0].clone());
}

pub fn precond_8(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[1].shape.len() != lhs_metadata[0].shape.len() {
        return false;
    }
    for (i, &dim) in lhs_metadata[1].shape.iter().enumerate() {
        if dim != lhs_metadata[0].shape[i] {
            return false;
        }
    }

    true
}

pub fn metadata_8(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 1];
    rhs_metadata
}

pub fn set_shapes_8(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
}

pub fn precond_9(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    if lhs_metadata[0].dtype != Dtype::BF16 {
        return false;
    }

    if lhs_metadata[0].shape.len() != lhs_metadata[2].shape.len() {
        return false;
    }
    for (i, &dim) in lhs_metadata[0].shape.iter().enumerate() {
        if dim != lhs_metadata[2].shape[i] {
            return false;
        }
    }

    true
}

pub fn metadata_9(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 1];
    rhs_metadata
}

pub fn set_shapes_9(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
}

// Rule 10: (?x) => (multiply ?x (broadcast_? (constant_?)))
// Fires on I8 and I32 tensors. The constant payload carries the dtype (e.g. "1:s8[]")
// so that I8 and I32 constants remain distinct in the egraph.
pub fn precond_10(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype != Dtype::I8 && lhs_metadata[0].dtype != Dtype::I32 {
        return false;
    }
    true
}

pub fn metadata_10(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[1] = Some(format!("1:{}[]", lhs_metadata[0].dtype));
    let shape_str = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    rhs_metadata[2] = Some(shape_str);
    rhs_metadata
}

pub fn set_shapes_10(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1], dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[0].clone());
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[0].clone());
}

// Rule 11: (reverse_? ?x) => (dot ?x (reverse_? eye_?))
// A @ P reverses the column index (dimensions={1}). Rules 27/28 mirror this
// for dimensions={0} and dimensions={0,1} respectively, so the three
// preconditions partition on the reversed-dimension payload and stay disjoint.
pub fn precond_11(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    // exact I8: emitter.cc hardcodes the eye's dtype to int8
    if lhs_metadata[0].dtype != Dtype::I8 { return false; }
    if lhs_metadata[0].shape != vec![16, 16] { return false; }
    let dims = match &lhs_enodes[1] {
        Some(TensorOp::OpReverse(data, _)) => data.replace(' ', ""),
        _ => panic!("OpReverse should have metadata!"),
    };
    if dims != "1" { return false; }
    true
}

pub fn metadata_11(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let mut metadata = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    metadata.push_str(&format!(",{:?}", lhs_metadata[0].dtype));

    // RHS postorder: ?x(0), eye_?(1), reverse_?(eye_?)(2), dot(?x, reverse_?)(3)
    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[1] = Some(metadata);
    rhs_metadata[2] = Some("0".to_string());
    rhs_metadata
}

pub fn set_shapes_11(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    // rhs_eclasses: ?x(0), eye(1), reverse(eye)(2), dot(3)
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[1].clone());
}

// Rule 12: (broadcast_? ?x) => (dot ?x (broadcast_? (constant_?)))
// Broadcast via outer product: broadcast(x[N,1]) = dot(x, ones[1,M])
// Requires: input is a column vector [N,1] (N > 1); rule 25 mirrors this for a
// row-vector input [1,M], putting the ones matrix on the left instead, so the
// two preconditions stay disjoint.
pub fn precond_12(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].is_const { return false; }
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];
    if output.shape.len() != 2 { return false; }
    // Input must be a strict column vector: last dim == 1, first dim != 1.
    if input.shape.len() == 2 {
        if input.shape[1] != 1 || input.shape[0] == 1 { return false; }
    } else {
        return false;
    }
    true
}

pub fn metadata_12(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];

    // Input is [N,1] column vector, output is [N,M]
    let k = if input.shape.len() == 2 { input.shape[1] } else { 1 };
    let m = output.shape[1];

    // RHS postorder: ?x(0), constant(1), broadcast(2), dot(3)
    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[1] = Some(format!("1:{}[]", input.dtype));
    rhs_metadata[2] = Some(format!("{},{}", k, m));
    rhs_metadata
}

pub fn set_shapes_12(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];

    let k = if input.shape.len() == 2 { input.shape[1] } else { 1 };
    let m = output.shape[1];

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![k, m], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[1].clone());
}

// The single axis a matched reduce-add removes, from the enode payload.
// Rank-1 reduce output only; any payload but "0" or "1" gives None.
fn reduce_axis(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    lhs_enodes: &Vec<Option<TensorOp>>,
) -> Option<usize> {
    if egraph[lhs_eclasses[1]].data.shape.len() != 1 {
        return None;
    }
    let dims = match &lhs_enodes[1] {
        Some(TensorOp::OpReduceAdd(data, _)) => data.replace(' ', ""),
        _ => panic!("OpReduceAdd should have metadata!"),
    };
    match dims.as_str() {
        "0" => Some(0),
        "1" => Some(1),
        _ => None,
    }
}

// Rule 13: (reshape_? (reduce-add_? ?x)) => (dot ?x (broadcast_? (constant_?)))
// reduce(A[N,K], dim=1) = dot(A, ones[K,1]) -> [N,1]. I32 goes to rule 23, axis 0 to rule 30.
// LHS postorder: ?x(0), reduce(1), reshape(2) -> 3 eclasses
pub fn precond_13(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].dtype == Dtype::I32 { return false; }
    if lhs_metadata[0].is_const { return false; }
    if lhs_metadata[0].shape.len() != 2 { return false; }
    if reduce_axis(egraph, lhs_eclasses, lhs_enodes) != Some(1) { return false; }
    lhs_metadata[2].shape == vec![lhs_metadata[0].shape[0], 1]
}

pub fn metadata_13(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let k = lhs_metadata[0].shape[1];

    // RHS postorder: ?x(0), constant(1), broadcast(2), dot(3)
    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[1] = Some(format!("1:{}[]", lhs_metadata[0].dtype));
    rhs_metadata[2] = Some(format!("{},1", k));
    rhs_metadata
}

pub fn set_shapes_13(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    let k = lhs_metadata[0].shape[1];

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![k, 1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[2].clone());
}

// Rule 14: (subtract ?a ?b) => (add ?a (negate ?b))
pub fn precond_14(_egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    true
}
pub fn metadata_14(_egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    vec![None; 4]
}
pub fn set_shapes_14(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[1].clone());
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[2].clone());
}

// Rule 15: (negate ?x) => (multiply ?x (broadcast_? (constant_?)))
// Creates multiply with constant -1 for mvin_spad(scale=-1).
pub fn precond_15(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype != Dtype::I8 { return false; }
    true
}
pub fn metadata_15(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shape_str = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[1] = Some(format!("-1:{}[]", lhs_metadata[0].dtype));
    rhs_metadata[2] = Some(shape_str);
    rhs_metadata
}
pub fn set_shapes_15(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1], dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[0].clone());
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[1].clone());
}

// Rule 16: (clamp ?lo ?x ?hi) => (maximum ?lo (minimum ?x ?hi))
pub fn precond_16(_egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 4);
    true
}
pub fn metadata_16(_egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 4);
    vec![None; 5]
}
pub fn set_shapes_16(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 4);
    assert_eq!(rhs_eclasses.len(), 5);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[3].clone());
    egraph.set_analysis_data(rhs_eclasses[4], lhs_metadata[3].clone());
}

// Rule 17: (maximum ?a ?b) => (add (maximum (subtract ?a ?b) (broadcast_? (constant_?))) ?b)
// max(A,B) = relu(A-B) + B where relu = maximum(x, 0) matched by mvout_*_relu.
pub fn precond_17(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].is_const && lhs_metadata[1].is_const { return false; }
    true
}
pub fn metadata_17(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shape_str = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    // RHS postorder: ?a(0), ?b(1), subtract(2), constant(3), broadcast(4), maximum(5), add(6)
    let mut rhs_metadata = vec![None; 7];
    rhs_metadata[3] = Some(format!("0:{}[]", lhs_metadata[0].dtype));
    rhs_metadata[4] = Some(shape_str);
    rhs_metadata
}
pub fn set_shapes_17(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 7);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[2].clone());
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[5], lhs_metadata[2].clone());
    egraph.set_analysis_data(rhs_eclasses[6], lhs_metadata[2].clone());
}

// Rule 18: (minimum ?a ?b) => (subtract ?a (maximum (subtract ?a ?b) (broadcast_? (constant_?))))
// min(A,B) = A - relu(A-B).
pub fn precond_18(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].is_const && lhs_metadata[1].is_const { return false; }
    true
}
pub fn metadata_18(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shape_str = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    // RHS postorder: ?a(0), ?b(1), subtract(2), constant(3), broadcast(4), maximum(5), subtract_outer(6)
    let mut rhs_metadata = vec![None; 7];
    rhs_metadata[3] = Some(format!("0:{}[]", lhs_metadata[0].dtype));
    rhs_metadata[4] = Some(shape_str);
    rhs_metadata
}
pub fn set_shapes_18(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 7);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[2].clone());
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[5], lhs_metadata[2].clone());
    egraph.set_analysis_data(rhs_eclasses[6], lhs_metadata[2].clone());
}

// Rule 19: (?x) => (convert_? (convert_? ?x))
// Like rule 4 (bitcvt pairs) but for pred types: introduces convert(f32, convert(pred, x))
// Enables compare_f32 to absorb compare->convert and select_f32 to absorb convert->select
pub fn precond_19(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 1);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    lhs_metadata[0].dtype == Dtype::Pred
}
pub fn metadata_19(_egraph: &EGraph<TensorOp, TensorInfo>, _lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    // RHS postorder: ?x(0), convert_?(inner, pred->f32)(1), convert_?(outer, f32->pred)(2)
    let mut rhs_metadata = vec![None; 3];
    rhs_metadata[1] = Some("f32".to_string());
    rhs_metadata[2] = Some("pred".to_string());
    rhs_metadata
}
pub fn set_shapes_19(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 1);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    // rhs[1] = inner convert: pred->f32 (same shape, f32 dtype)
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::FP32, is_const: false });
    // rhs[2] = outer convert: f32->pred (same shape, pred dtype) -- unions back to original
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::Pred, is_const: false });
}

// True if some enode tree under this eclass reaches no Var (kernel parameter).
// Mirrors detect_constants/op_repr in extractor/utils.rs: such subtrees are folded to
// exact HBM constants, so the lossy f32 shift decompositions must not be unioned in.
fn is_input_free(egraph: &EGraph<TensorOp, TensorInfo>, eclass: Id, visited: &mut HashSet<Id>) -> bool {
    // cycle guard, same stack-scoped visited set as op_repr
    if visited.contains(&eclass) {
        return false;
    }
    visited.insert(eclass);
    let mut free = false;
    for en in egraph[eclass].nodes.iter() {
        // Var is a kernel parameter; DetectedConst does not exist yet during rewriting
        if matches!(en, TensorOp::Var(_) | TensorOp::DetectedConst(_)) {
            continue;
        }
        if en.children().iter().all(|c| is_input_free(egraph, *c, visited)) {
            free = true;
            break;
        }
    }
    visited.remove(&eclass);
    free
}

// Rule 20: (shift-left ?x ?y) =>
//   (convert_? (multiply (convert_? ?x) (power (broadcast_? (constant_?)) (convert_? ?y))))
// Decompose shift-left into multiply by power-of-2, going through f32 because NKI
// has no shift primitive but does have multiply and power.
// Fires only on u32/s32 shift-left (the only types that appear in TPUGraphs kernels).
pub fn precond_20(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dt = lhs_metadata[2].dtype;
    if !matches!(dt, Dtype::U32 | Dtype::I32) {
        return false;
    }
    // fully constant shifts stay exact via constant folding
    !(is_input_free(egraph, lhs_eclasses[0], &mut HashSet::new())
        && is_input_free(egraph, lhs_eclasses[1], &mut HashSet::new()))
}
pub fn metadata_20(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    // RHS postorder (children before parents, leaves visited tree-left-to-right):
    //  0: ?x
    //  1: constant_?            -> "2:f32[]"
    //  2: broadcast_? constant -> shape of LHS shift-left output
    //  3: ?y
    //  4: convert_? ?y         -> "f32"
    //  5: power(broadcast, convert_y)
    //  6: convert_? power      -> dtype of LHS shift-left output ("u32" or "s32")
    //  7: multiply(?x, convert) -> the shift dtype, so it wraps as the shift does
    let lhs_md_shift: TensorInfo = egraph[lhs_eclasses[2]].data.clone();
    let shape_str: String = lhs_md_shift.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let out_dtype = match lhs_md_shift.dtype {
        Dtype::U32 => "u32",
        Dtype::I32 => "s32",
        _ => "u32",
    };
    let mut rhs_metadata = vec![None; 8];
    rhs_metadata[1] = Some("2:f32[]".to_string());
    rhs_metadata[2] = Some(shape_str);
    rhs_metadata[4] = Some("f32".to_string());
    rhs_metadata[6] = Some(out_dtype.to_string());
    rhs_metadata
}
pub fn set_shapes_20(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 8);
    let lhs_md: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shift_shape = lhs_md[2].shape.clone();
    let shift_dtype = lhs_md[2].dtype;
    // 1: constant 2.0 (scalar f32)
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![], dtype: Dtype::FP32, is_const: true });
    // 2: broadcast scalar to shift output shape
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    // 4: convert(?y) -> f32, same shape as ?y
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: lhs_md[1].shape.clone(), dtype: Dtype::FP32, is_const: false });
    // 5: power(broadcast, convert_y) -> f32; 2^k is exact in f32 for every k
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    // 6: convert(power) -> the shift dtype, so the multiply below is integer
    egraph.set_analysis_data(rhs_eclasses[6],
        TensorInfo { shape: shift_shape.clone(), dtype: shift_dtype, is_const: false });
    // 7: multiply(?x, 2^k) in the shift dtype: exact, and wraps as the shift does
    egraph.set_analysis_data(rhs_eclasses[7],
        TensorInfo { shape: shift_shape, dtype: shift_dtype, is_const: false });
}

// Rule 20 keeps ?x in its own dtype: only the shift amount goes through f32, and
// 2^k is exact there for every k, so the multiply wraps exactly as the shift does.

// Rule 21: (shift-right-logical ?x ?y) =>
//   (convert_? (divide (convert_? ?x) (power (broadcast_? (constant_?)) (convert_? ?y))))
// Unsigned right-shift as divide-by-power-of-2 through f32; truncation yields floor.
// U32 only: on I32 the f32 divide computes an arithmetic shift, not a logical one.
pub fn precond_21(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dt = lhs_metadata[2].dtype;
    if dt != Dtype::U32 {
        return false;
    }
    // fully constant shifts stay exact via constant folding
    !(is_input_free(egraph, lhs_eclasses[0], &mut HashSet::new())
        && is_input_free(egraph, lhs_eclasses[1], &mut HashSet::new()))
}
pub fn metadata_21(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    // Same RHS structure as rule 20 with divide replacing multiply.
    let lhs_md_shift: TensorInfo = egraph[lhs_eclasses[2]].data.clone();
    let shape_str: String = lhs_md_shift.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let out_dtype = match lhs_md_shift.dtype {
        Dtype::U32 => "u32",
        Dtype::I32 => "s32",
        _ => "u32",
    };
    let mut rhs_metadata = vec![None; 9];
    rhs_metadata[1] = Some("f32".to_string());
    rhs_metadata[2] = Some("2:f32[]".to_string());
    rhs_metadata[3] = Some(shape_str);
    rhs_metadata[5] = Some("f32".to_string());
    rhs_metadata[8] = Some(out_dtype.to_string());
    rhs_metadata
}
pub fn set_shapes_21(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 9);
    let lhs_md: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shift_shape = lhs_md[2].shape.clone();
    let shift_dtype = lhs_md[2].dtype;
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_md[0].shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![], dtype: Dtype::FP32, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: lhs_md[1].shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[6],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[7],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[8],
        TensorInfo { shape: shift_shape, dtype: shift_dtype, is_const: false });
}

// Rule 22: (shift-right-arithmetic ?x ?y) =>
//   (convert_? (divide (convert_? ?x) (power (broadcast_? (constant_?)) (convert_? ?y))))
// Same decomposition as rule 21.
// Exact only for non-negative operands: the truncating convert back to s32 rounds
// toward zero where XLA's arithmetic right shift floors, so a negative operand with
// a set low bit is off by one. Operand sign is a runtime value and cannot be gated.
pub fn precond_22(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dt = lhs_metadata[2].dtype;
    if !matches!(dt, Dtype::U32 | Dtype::I32) {
        return false;
    }
    // fully constant shifts stay exact via constant folding
    !(is_input_free(egraph, lhs_eclasses[0], &mut HashSet::new())
        && is_input_free(egraph, lhs_eclasses[1], &mut HashSet::new()))
}
pub fn metadata_22(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> Vec<Option<String>> {
    let lhs_md_shift: TensorInfo = egraph[lhs_eclasses[2]].data.clone();
    let shape_str: String = lhs_md_shift.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let out_dtype = match lhs_md_shift.dtype {
        Dtype::U32 => "u32",
        Dtype::I32 => "s32",
        _ => "s32",
    };
    let mut rhs_metadata = vec![None; 9];
    rhs_metadata[1] = Some("f32".to_string());
    rhs_metadata[2] = Some("2:f32[]".to_string());
    rhs_metadata[3] = Some(shape_str);
    rhs_metadata[5] = Some("f32".to_string());
    rhs_metadata[8] = Some(out_dtype.to_string());
    rhs_metadata
}
pub fn set_shapes_22(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 9);
    let lhs_md: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let shift_shape = lhs_md[2].shape.clone();
    let shift_dtype = lhs_md[2].dtype;
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_md[0].shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![], dtype: Dtype::FP32, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: lhs_md[1].shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[6],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[7],
        TensorInfo { shape: shift_shape.clone(), dtype: Dtype::FP32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[8],
        TensorInfo { shape: shift_shape, dtype: shift_dtype, is_const: false });
}

// Rule 23: (reshape_? (reduce-add_? ?x)) => (dot ?x (convert_? (broadcast_? (constant_?))))
// The I32 sibling of rule 13; the convert makes it match matmul32.
pub fn precond_23(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype != Dtype::I32 { return false; }
    if lhs_metadata[0].is_const { return false; }
    if lhs_metadata[0].shape.len() != 2 { return false; }
    if reduce_axis(egraph, lhs_eclasses, lhs_enodes) != Some(1) { return false; }
    lhs_metadata[2].shape == vec![lhs_metadata[0].shape[0], 1]
}

pub fn metadata_23(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let k = lhs_metadata[0].shape[1];

    let mut rhs_metadata = vec![None; 5];
    rhs_metadata[1] = Some(format!("1:{}[]", Dtype::I8));
    rhs_metadata[2] = Some(format!("{},1", k));
    rhs_metadata[3] = Some(format!("{}", Dtype::I32));
    rhs_metadata
}

pub fn set_shapes_23(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 5);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let k = lhs_metadata[0].shape[1];

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![k, 1], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: vec![k, 1], dtype: Dtype::I32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[4], lhs_metadata[2].clone());
}

// Rule 24: (dot ?a ?b) => (convert_? (dot (convert_? ?a) (convert_? ?b)))
pub fn precond_24(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    // Gate on s8 so the s32 dot this produces cannot match again.
    if lhs_metadata[2].dtype != Dtype::I8 {
        return false;
    }
    for operand in &lhs_metadata[0..2] {
        if operand.shape.len() != 2 {
            return false;
        }
        // Only real s8 matrices; constant and vector operands never reach the accumulator.
        if operand.is_const || operand.dtype != Dtype::I8 {
            return false;
        }
        if operand.shape.iter().any(|&d| d == 1) {
            return false;
        }
    }
    true
}

pub fn metadata_24(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let mut rhs_metadata = vec![None; 6];
    rhs_metadata[1] = Some("I32".to_string());
    rhs_metadata[3] = Some("I32".to_string());
    rhs_metadata[5] = Some("I8".to_string());
    rhs_metadata
}

pub fn set_shapes_24(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 6);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: lhs_metadata[1].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: lhs_metadata[2].shape.clone(), dtype: Dtype::I32, is_const: false, });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: lhs_metadata[2].shape.clone(), dtype: Dtype::I8, is_const: false, });
}

// Rule 25: (broadcast_? ?x) => (dot (broadcast_? (constant_?)) ?x)
pub fn precond_25(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].is_const { return false; }
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];
    if output.shape.len() != 2 { return false; }
    // Input must be a strict row vector: first dim == 1, last dim != 1.
    if input.shape.len() == 2 {
        if input.shape[0] != 1 || input.shape[1] == 1 { return false; }
    } else {
        return false;
    }
    true
}

pub fn metadata_25(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];

    // Input is [1,K] row vector, output is [N,K]
    let k = input.shape[0];
    let n = output.shape[0];

    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[0] = Some(format!("1:{}[]", input.dtype));
    rhs_metadata[1] = Some(format!("{},{}", n, k));
    rhs_metadata
}

pub fn set_shapes_25(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    let input = &lhs_metadata[0];
    let output = &lhs_metadata[1];

    let k = input.shape[0];
    let n = output.shape[0];

    egraph.set_analysis_data(rhs_eclasses[0],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![n, k], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[1].clone());
}

// Rule 26: (reshape_? (reduce-add_? ?x)) => (dot (convert_? (broadcast_? (constant_?))) ?x)
// reduce(A[N,K], dim=0) = dot(ones[1,N], A) -> [1,K]. The I32 sibling of rule 30.
pub fn precond_26(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype != Dtype::I32 { return false; }
    if lhs_metadata[0].is_const { return false; }
    if lhs_metadata[0].shape.len() != 2 { return false; }
    if reduce_axis(egraph, lhs_eclasses, lhs_enodes) != Some(0) { return false; }
    lhs_metadata[2].shape == vec![1, lhs_metadata[0].shape[1]]
}

pub fn metadata_26(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let k = lhs_metadata[0].shape[0];

    let mut rhs_metadata = vec![None; 5];
    rhs_metadata[0] = Some(format!("1:{}[]", Dtype::I8));
    rhs_metadata[1] = Some(format!("1,{}", k));
    rhs_metadata[2] = Some(format!("{}", Dtype::I32));
    rhs_metadata
}

pub fn set_shapes_26(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 5);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let k = lhs_metadata[0].shape[0];

    egraph.set_analysis_data(rhs_eclasses[0],
        TensorInfo { shape: vec![1], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1, k], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[2],
        TensorInfo { shape: vec![1, k], dtype: Dtype::I32, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[4], lhs_metadata[2].clone());
}

// Rule 27: (reverse_? ?x) => (dot (reverse_? eye_?) ?x)
pub fn precond_27(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    // exact I8: emitter.cc hardcodes the eye's dtype to int8
    if lhs_metadata[0].dtype != Dtype::I8 { return false; }
    if lhs_metadata[0].shape != vec![16, 16] { return false; }
    let dims = match &lhs_enodes[1] {
        Some(TensorOp::OpReverse(data, _)) => data.replace(' ', ""),
        _ => panic!("OpReverse should have metadata!"),
    };
    if dims != "0" { return false; }
    true
}

pub fn metadata_27(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let mut metadata = lhs_metadata[0].shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    metadata.push_str(&format!(",{:?}", lhs_metadata[0].dtype));

    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[0] = Some(metadata);
    rhs_metadata[1] = Some("0".to_string());
    rhs_metadata
}

pub fn set_shapes_27(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    // rhs_eclasses: eye(0), reverse(eye)(1), ?x(2), dot(3)
    egraph.set_analysis_data(rhs_eclasses[0],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: lhs_metadata[0].shape.clone(), dtype: lhs_metadata[0].dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[1].clone());
}

// Rule 28: (reverse_? ?x) => (reverse_? (reverse_? ?x))
// Splits dims={0,1} into two single-axis reverses (rules 11/27).
pub fn precond_28(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 2);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].shape != vec![16, 16] { return false; }
    let dims = match &lhs_enodes[1] {
        Some(TensorOp::OpReverse(data, _)) => data.replace(' ', ""),
        _ => panic!("OpReverse should have metadata!"),
    };
    if dims != "0,1" { return false; }
    true
}

pub fn metadata_28(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 2);

    // Reversing both axes is reversing each in turn; rules 11 and 27 then lower each one.
    // Emitting the two dots directly here instead inflates the egraph enough to stall the
    // extractor on kernels with several reverses.
    // RHS postorder: ?x(0), reverse{1}(?x)(1), reverse{0}(...)(2)
    let mut rhs_metadata = vec![None; 3];
    rhs_metadata[1] = Some("1".to_string());
    rhs_metadata[2] = Some("0".to_string());
    rhs_metadata
}

pub fn set_shapes_28(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 2);
    assert_eq!(rhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    // Both intermediate reverses have the operand's shape and dtype.
    egraph.set_analysis_data(rhs_eclasses[1], lhs_metadata[0].clone());
    egraph.set_analysis_data(rhs_eclasses[2], lhs_metadata[1].clone());
}

// Rule 29: (update-slice_? ?a ?b) => ?b
// A full-shape update covers the operand: XLA clamps starts to 0.
pub fn precond_29(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, _lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    // Update shape must equal the operand shape.
    if lhs_metadata[1].shape.len() != lhs_metadata[0].shape.len() {
        return false;
    }
    for (i, &dim) in lhs_metadata[1].shape.iter().enumerate() {
        if dim != lhs_metadata[0].shape[i] {
            return false;
        }
    }

    true
}

pub fn metadata_29(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();

    let rhs_metadata = vec![None; 1];
    rhs_metadata
}

pub fn set_shapes_29(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 1);
    let _lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
}

// Rule 30: (reshape_? (reduce-add_? ?x)) => (dot (broadcast_? (constant_?)) ?x)
// The non-I32 mirror of rule 26; rule 26 is I32-only.
pub fn precond_30(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype == Dtype::U8 { return false; }
    if lhs_metadata[0].dtype == Dtype::I32 { return false; }
    if lhs_metadata[0].is_const { return false; }
    if lhs_metadata[0].shape.len() != 2 { return false; }
    if reduce_axis(egraph, lhs_eclasses, lhs_enodes) != Some(0) { return false; }
    lhs_metadata[2].shape == vec![1, lhs_metadata[0].shape[1]]
}

pub fn metadata_30(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let n = lhs_metadata[0].shape[0];

    // RHS postorder: constant(0), broadcast(1), ?x(2), dot(3)
    let mut rhs_metadata = vec![None; 4];
    rhs_metadata[0] = Some(format!("1:{}[]", lhs_metadata[0].dtype));
    rhs_metadata[1] = Some(format!("1,{}", n));
    rhs_metadata
}

pub fn set_shapes_30(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 4);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let dtype = lhs_metadata[0].dtype;
    let n = lhs_metadata[0].shape[0];

    egraph.set_analysis_data(rhs_eclasses[0],
        TensorInfo { shape: vec![1], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1, n], dtype, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3], lhs_metadata[2].clone());
}

// Rule 31: (reshape_? (reduce-add_? ?x))
//   => (bitcvt (reshape_? (reshape_? (bitcvt (dot (broadcast_? (constant_?)) ?x)))))
// Rule 30 for a [K,1] output: the same bytes in a different spad tiling, relayed
// through the HBM byte view. I8 only, since the flat reshape assumes a 1-byte element.
pub fn precond_31(egraph: &EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, lhs_enodes: &Vec<Option<TensorOp>>) -> bool {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    if lhs_metadata[0].dtype != Dtype::I8 { return false; }
    if lhs_metadata[0].is_const { return false; }
    if lhs_metadata[0].shape.len() != 2 { return false; }
    if reduce_axis(egraph, lhs_eclasses, lhs_enodes) != Some(0) { return false; }
    lhs_metadata[2].shape == vec![lhs_metadata[0].shape[1], 1]
}

pub fn metadata_31(
    egraph: &EGraph<TensorOp, TensorInfo>,
    lhs_eclasses: &Vec<Id>,
    _lhs_enodes: &Vec<Option<TensorOp>>,
) -> Vec<Option<String>> {
    assert_eq!(lhs_eclasses.len(), 3);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let n = lhs_metadata[0].shape[0];
    let k = lhs_metadata[0].shape[1];

    // RHS postorder: constant(0), broadcast(1), ?x(2), dot(3), bitcvt(4), reshape flat(5),
    //                reshape out(6), bitcvt(7)
    let mut rhs_metadata = vec![None; 8];
    rhs_metadata[0] = Some(format!("1:{}[]", Dtype::I8));
    rhs_metadata[1] = Some(format!("1,{}", n));
    rhs_metadata[5] = Some(format!("{}", k));
    rhs_metadata[6] = Some(lhs_metadata[2].shape.iter().join(","));
    rhs_metadata
}

pub fn set_shapes_31(egraph: &mut EGraph<TensorOp, TensorInfo>, lhs_eclasses: &Vec<Id>, rhs_eclasses: &Vec<Id>) {
    assert_eq!(lhs_eclasses.len(), 3);
    assert_eq!(rhs_eclasses.len(), 8);
    let lhs_metadata: Vec<TensorInfo> = lhs_eclasses.iter().map(|id| egraph[*id].data.clone()).collect();
    let n = lhs_metadata[0].shape[0];
    let k = lhs_metadata[0].shape[1];

    egraph.set_analysis_data(rhs_eclasses[0],
        TensorInfo { shape: vec![1], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[1],
        TensorInfo { shape: vec![1, n], dtype: Dtype::I8, is_const: true });
    egraph.set_analysis_data(rhs_eclasses[3],
        TensorInfo { shape: vec![1, k], dtype: Dtype::I8, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[4],
        TensorInfo { shape: vec![1, k], dtype: Dtype::U8, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[5],
        TensorInfo { shape: vec![k], dtype: Dtype::U8, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[6],
        TensorInfo { shape: lhs_metadata[2].shape.clone(), dtype: Dtype::U8, is_const: false });
    egraph.set_analysis_data(rhs_eclasses[7], lhs_metadata[2].clone());
}
