use anti_deepseek::{text, username, vision::ImageDetector};
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::{
    fs,
    io::{self, Read},
    path::PathBuf,
};

#[derive(Parser)]
#[command(version, about = "离线风格和角色识别")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// 判断文本风格。省略正文时读取 stdin
    Text {
        /// 单独运行指定的线性 JSON 或字符卷积 ONNX 模型
        #[arg(long)]
        model: Option<PathBuf>,
        /// 用校准过的字符卷积 ONNX 模型复核内置模型命中的评论
        #[arg(long, conflicts_with = "model")]
        review: Option<PathBuf>,
        text: Vec<String>,
    },
    /// 判断用户名风格
    Username { name: String },
    /// 判断图片中是否出现小鲸鱼
    Image {
        #[arg(long, default_value = "encoder.onnx")]
        encoder: PathBuf,
        path: PathBuf,
    },
}
fn main() -> Result<()> {
    let result = match Cli::parse().command {
        Command::Text {
            model,
            review,
            text: words,
        } => {
            let mut input = words.join(" ");
            if words.is_empty() {
                io::stdin().read_to_string(&mut input)?;
            }
            let prediction = match (model, review) {
                (Some(path), _) => {
                    text::TextDetector::from_bytes(&fs::read(path)?)?.predict(&input)?
                }
                (_, Some(path)) => {
                    text::TextDetector::with_review(&fs::read(path)?)?.predict(&input)?
                }
                _ => text::DEFAULT.predict(&input)?,
            };
            serde_json::to_string(&prediction)?
        }
        Command::Username { name } => serde_json::to_string(&username::predict(&name)?)?,
        Command::Image { encoder, path } => {
            serde_json::to_string(&ImageDetector::open(&encoder)?.predict(&path)?)?
        }
    };
    println!("{result}");
    Ok(())
}
