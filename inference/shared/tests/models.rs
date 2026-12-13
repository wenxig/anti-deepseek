use anti_deepseek::{text, username};

#[test]
fn trained_style_scores_match_reference() {
    for (input, expected) in [
        ("你好".to_owned(), -3.922683700933892),
        ("首先，我建议你试试！".to_owned(), -5.637421449046168),
        ("🐳".repeat(245), -1.3805297737605318),
        ("DeepSeek ＡＢＣ１２３".to_owned(), -1.7526054979406882),
        ("  🐋".repeat(180) + "abc", -3.2397317400327217),
        ("DeepSeek".to_owned(), -1.9483680533882652),
        (
            "主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。".to_owned(),
            3.087047618768341,
        ),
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
