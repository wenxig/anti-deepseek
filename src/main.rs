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
        #[arg(long)]
        model: Option<PathBuf>,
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
        Command::Text { model, text: words } => {
            let mut input = words.join(" ");
            if words.is_empty() {
                io::stdin().read_to_string(&mut input)?;
            }
            let prediction = match model {
                Some(path) => {
                    text::TextDetector::load(&fs::read_to_string(path)?)?.predict(&input)?
                }
                None => text::DEFAULT.predict(&input)?,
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
