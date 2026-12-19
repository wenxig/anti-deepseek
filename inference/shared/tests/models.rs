use anti_deepseek::{text, username};

#[test]
fn trained_style_scores_match_reference() {
    for (input, expected) in [
        ("你好".to_owned(), -9.869132877181196),
        ("首先，我建议你试试！".to_owned(), -6.257527740719043),
        ("🐳".repeat(245), -5.171998768507372),
        ("DeepSeek ＡＢＣ１２３".to_owned(), -5.71434586216497),
        ("  🐋".repeat(180) + "abc", -8.946673068660495),
        ("DeepSeek".to_owned(), -4.519701070670919),
        (
            "主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。".to_owned(),
            4.99862591078802,
        ),
    ] {
        let result = text::DEFAULT.predict(&input).unwrap();
        assert_eq!(
            result.threshold,
            if input.trim().chars().count() <= 24 {
                3.2923597573344883
            } else {
                1.511063542337932
            }
        );
        assert!((result.score - expected).abs() < 1e-10);
        assert_eq!(result.like_deep_seek, expected >= result.threshold);
    }
    assert!(text::DEFAULT.predict("\u{feff} ").is_err());
}

#[test]
fn username_tree_returns_both_classes() {
    assert_eq!(
        username::predict("旅途中的大肥鱼").unwrap().label,
        "avatar_match"
    );
    assert_eq!(username::predict("鲸鱼").unwrap().label, "control");
    assert!(username::predict("  ").is_err());
}

#[test]
fn sequence_and_review_match_reference() {
    let bytes = include_bytes!("../../text/sequence.onnx");
    let cnn = text::TextDetector::from_bytes(bytes).unwrap();
    let review = text::TextDetector::with_review(bytes).unwrap();
    for (input, expected) in [
        ("你好".to_owned(), -9.39488697052002),
        ("\u{feff} 你好  ".to_owned(), -9.39488697052002),
        ("🐳".repeat(245), -12.593124389648438),
        ("甲".repeat(82) + &"🐳".repeat(45), -10.134413719177246),
        (
            "主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。".to_owned(),
            2.7324421405792236,
        ),
    ] {
        let single = cnn.predict(&input).unwrap();
        assert!((single.score - expected).abs() < 1e-4);
        assert_eq!(single.like_deep_seek, expected >= single.threshold);
        let first = text::DEFAULT.predict(&input).unwrap();
        let checked = review.predict(&input).unwrap();
        let combined = first.score + if first.like_deep_seek { expected } else { 0. };
        assert!((checked.score - combined).abs() < 1e-4);
        assert_eq!(checked.like_deep_seek, combined >= checked.threshold);
    }
    assert!(review.predict(" ").is_err());
    assert!(text::TextDetector::from_bytes(include_bytes!("../../text/score.onnx")).is_err());
}

#[test]
fn text_model_autodetects_json() {
    let model = text::TextDetector::from_bytes(include_bytes!("../../text/style.json")).unwrap();
    assert_eq!(
        model.predict("你好").unwrap().score,
        text::DEFAULT.predict("你好").unwrap().score
    );
}

#[test]
fn short_threshold_counts_trimmed_codepoints() {
    let json = |short: f64| {
        serde_json::json!({
            "version": 3, "bins": 1, "weights": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==",
            "scale": 1.0, "bias": 1.0, "threshold": 0.5, "shortThreshold": short
        })
        .to_string()
    };
    let model = text::TextDetector::load(&json(1.5)).unwrap();
    let short = model
        .predict(&format!("  {}\u{feff}", "🐳".repeat(24)))
        .unwrap();
    let long = model.predict(&"🐳".repeat(25)).unwrap();
    assert_eq!(short.threshold, 1.5);
    assert!(!short.like_deep_seek);
    assert_eq!(long.threshold, 0.5);
    assert!(long.like_deep_seek);
    assert!(text::TextDetector::load(&json(0.1)).is_err());
}
