import { join } from 'node:path';
const outfile = join(
  process.argv[2] ?? 'build',
  process.platform === 'win32' ? 'collect-bili.exe' : 'collect-bili',
);
await Bun.build({
  entrypoints: [join(import.meta.dir, 'main.ts')],
  compile: { outfile, autoloadDotenv: false },
});
console.log(outfile);
