// 前端免构建，没有打包器帮我们查语法。
// 该脚本提取每个 HTML 中的内联 <script> 并用 V8 编译（只查语法、不执行），
// 可在提交前/CI 中快速发现模板字符串、括号不匹配等低级错误。
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import vm from "node:vm";

const dir = process.argv[2] || "frontend";
let failures = 0;
let blocks = 0;

for (const file of readdirSync(dir).filter((f) => f.endsWith(".html"))) {
  const html = readFileSync(join(dir, file), "utf8");
  const re = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi;
  let m;
  let i = 0;
  while ((m = re.exec(html))) {
    i += 1;
    blocks += 1;
    try {
      new vm.Script(m[1], { filename: `${file}#inline${i}` });
    } catch (e) {
      failures += 1;
      console.error(`✗ 语法错误 ${file} 内联脚本#${i}: ${e.message}`);
    }
  }
  console.log(`✓ ${file}（${i} 段内联脚本）`);
}

console.log(`\n共检查 ${blocks} 段脚本，失败 ${failures} 段。`);
process.exit(failures ? 1 : 0);
