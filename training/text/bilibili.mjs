import fs from 'node:fs';

function markdownVideos(file) {
  const videos = [];
  let video;
  const blocks = fs.readFileSync(file, 'utf8').trim().split(/\r?\n[ \t]*\r?\n/);
  for (const block of blocks) {
    if (block.startsWith('## ')) {
      video = { id: block.slice(3).trim(), comments: [] };
      videos.push(video);
      continue;
    }
    const lines = block.split(/\r?\n/);
    if (!video || !lines.every(line => line.startsWith('>'))) {
      throw new Error('B 站 Markdown 评论格式异常');
    }
    const text = lines.map(line => line.replace(/^> ?/, '').trimEnd()).join('\n')
      .replace(/\\([\p{P}\p{S}])/gu, '$1');
    video.comments.push(text);
  }
  return videos;
}

export function bilibiliComments() {
  const base = 'datasets/text/corpus/bilibili-3546863961639203-comments';
  const original = JSON.parse(fs.readFileSync(base + '.json')).videos.map(video => ({
    id: video.bvid,
    comments: video.pages.flatMap(page => page.comments.map(comment => comment.text))
  }));
  const videos = [...original, ...markdownVideos(base + '-4-6.md')];
  const splits = ['train', 'valid', 'test', 'train', 'train', 'test'];
  if (original.length !== 3 || videos.length !== splits.length) throw new Error('请为新增视频指定分区');
  const seen = new Set();
  return videos.flatMap((video, index) => video.comments.flatMap(comment => {
    const text = comment.trim();
    if (!text || seen.has(text)) return [];
    seen.add(text);
    return [{ question: video.id, source: 'bilibili', text, label: 0, split: splits[index] }];
  }));
}
