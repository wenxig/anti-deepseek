use anti_deepseek::{text, username};

#[test]
fn trained_style_scores_match_reference() {
    for (input, expected) in [
        ("你好".to_owned(), -0.6740386237822524),
        ("首先，我建议你试试！".to_owned(), 0.3326452970057291),
        ("🐳".repeat(245), 0.15408179344166775),
        ("DeepSeek ＡＢＣ１２３".to_owned(), -1.502579775182082),
        ("  🐋".repeat(180) + "abc", 2.7388337593329473),
        ("DeepSeek".to_owned(), -1.3284355051899062),
    ] {
        let result = text::DEFAULT.predict(&input).unwrap();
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
