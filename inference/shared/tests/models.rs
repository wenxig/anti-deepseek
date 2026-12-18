use anti_deepseek::{text, username};

#[test]
fn trained_style_scores_match_reference() {
    for (input, expected) in [
        ("你好".to_owned(), -9.878773987009515),
        ("首先，我建议你试试！".to_owned(), -5.220886678403785),
        ("🐳".repeat(245), -4.363533757095669),
        ("DeepSeek ＡＢＣ１２３".to_owned(), -4.904107751171923),
        ("  🐋".repeat(180) + "abc", -8.125623057238805),
        ("DeepSeek".to_owned(), -4.568354189611125),
        (
            "主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。".to_owned(),
            4.862444607787914,
        ),
    ] {
        let result = text::DEFAULT.predict(&input).unwrap();
        assert_eq!(result.threshold, 1.9413839);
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
        ("你好".to_owned(), -7.1214470863342285),
        ("\u{feff} 你好  ".to_owned(), -7.1214470863342285),
        ("🐳".repeat(245), -3.8944461345672607),
        ("甲".repeat(82) + &"🐳".repeat(45), -2.0716304779052734),
        (
            "主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。".to_owned(),
            0.6306091547012329,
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
