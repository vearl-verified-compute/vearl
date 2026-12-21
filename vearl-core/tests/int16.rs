//! The Rust judge of the 16-bit operations (docs/23) gives the results of the Python reference, and refuses what is out of bounds.
use serde_json::Value;
use vearl_core::int16::*;

fn list<T: TryFrom<i64>>(v: &Value) -> Vec<T>
where
    T::Error: std::fmt::Debug,
{
    v.as_array().unwrap().iter().map(|x| T::try_from(x.as_i64().unwrap()).unwrap()).collect()
}

fn num(v: &Value) -> i64 {
    v.as_i64().unwrap()
}

#[test]
fn the_rust_judge_reproduces_the_python_reference() {
    let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/int16.json")).unwrap();
    let data: Value = serde_json::from_str(&file).unwrap();
    assert_eq!(list::<i64>(&data["exp2_q30"]), EXP2_Q30.to_vec());
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 100, "{} cases", cases.len());
    for (k, c) in cases.iter().enumerate() {
        let op = c["op"].as_str().unwrap();
        let (m, s) = (c["m"].as_i64().unwrap_or(0) as u16, c["s"].as_i64().unwrap_or(1) as u8);
        let got: Vec<i64> = match op {
            "linear" => vec![linear_cell(&list::<i8>(&c["w"]), &list::<i16>(&c["x"]), m, s).unwrap() as i64],
            "matmul" => vec![matmul_cell(&list::<i16>(&c["a"]), &list::<i16>(&c["b"]), m, s).unwrap() as i64],
            "rmsnorm" => rmsnorm_group(&list::<i16>(&c["v"]), &list::<i64>(&c["gain"])).unwrap().into_iter().map(i64::from).collect(),
            "rope" => rope_head(&list::<i16>(&c["x"]), &list::<i16>(&c["cos"]), &list::<i16>(&c["sin"])).unwrap().into_iter().map(i64::from).collect(),
            "softmax" => softmax_row(&list::<i16>(&c["scores"]), m, s).unwrap().into_iter().map(i64::from).collect(),
            "mul" => vec![mul_cell(num(&c["a"]) as i16, num(&c["b"]) as i16, m, s).unwrap() as i64],
            "add" => vec![add_cell(num(&c["a"]) as i16, num(&c["b"]) as i16, num(&c["ma"]) as u16, num(&c["mb"]) as u16, s).unwrap() as i64],
            other => panic!("unknown operation {other}"),
        };
        let want: Vec<i64> = if c["out"].is_array() { list(&c["out"]) } else { vec![num(&c["out"])] };
        assert_eq!(got, want, "case {k} ({op})");
    }
}

#[test]
fn parameters_outside_the_bounds_are_refused() {
    assert!(linear_cell(&[1], &[1], 40000, 5).is_err());
    assert!(linear_cell(&[1], &[1], 5, 0).is_err());
    assert!(linear_cell(&[1], &[1], 5, 63).is_err());
    assert!(linear_cell(&[i8::MIN], &[1], 5, 5).is_err());
    assert!(linear_cell(&[1], &[i16::MIN], 5, 5).is_err());
    assert!(linear_cell(&[1, 2], &[1], 5, 5).is_err());
    assert!(matmul_cell(&vec![1; MAX_LEN + 1], &vec![1; MAX_LEN + 1], 5, 5).is_err());
    assert!(matmul_cell(&[], &[], 5, 5).is_err());
    assert!(rmsnorm_group(&[1, 2], &[MAX_GAIN + 1]).is_err());
    assert!(rmsnorm_group(&[1, 2], &[1, 2, 3]).is_err());
    assert!(rope_head(&[1, 2], &[16385], &[0]).is_err());
    assert!(rope_head(&[1, 2, 3], &[1], &[1]).is_err());
    assert!(softmax_row(&[], 5, 5).is_err());
    assert!(lut(&[0; 100], 3).is_err());
    assert!(add_cell(1, 1, 1, 40000, 5).is_err());
}
