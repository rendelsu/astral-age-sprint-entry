// Astral Age Sprint entrypoint: hand in the sheet of stills.
// Copies keyframes.jpg (the 8-still sheet of video.mp4, made with the
// exact commands in the bounty RULES.txt) to /output/entry.png and
// prints that path. Standard library only.
import { chmodSync, copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

process.umask(0o022);

const here = dirname(fileURLToPath(import.meta.url));
const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
mkdirSync(outDir, { recursive: true, mode: 0o755 });
const out = join(outDir, "entry.png");
copyFileSync(join(here, "keyframes.jpg"), out);
chmodSync(out, 0o644);
console.log(out);
