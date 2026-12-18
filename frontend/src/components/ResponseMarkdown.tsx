import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import type { Root } from "mdast";
import { visit } from "unist-util-visit";
import "katex/dist/katex.min.css";

// Consume code before delimiters. A single dollar must hug its formula and
// cannot close immediately before a digit (e.g. "$5 and $10").
const tokens = /^( {0,3})(`{3,}|~{3,})[^\n]*\n[\s\S]*?(?:^ {0,3}\2[`~]*[ \t]*$|(?![\s\S]))|(`+)[\s\S]*?\3|\\\$|\\\((.+?)\\\)|\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$|\$(?![\s$])((?:\\\$|[^$\n])+?)(?<!\s)\$(?!\d)|\$/gm;

function mathSource(source: string) {
  return source.replace(tokens, (raw, _indent, _fence, _ticks, parens, brackets, block, inline) => {
    const expression: string | undefined = parens ?? brackets ?? block ?? inline;
    if (expression === undefined) return raw === "$" ? "\\$" : raw;
    const delimiter = brackets || block ? "$$" : "$";
    return delimiter + expression.replace(/(?<!\\)%/g, "\\%") + delimiter;
  });
}

// remark-math treats single-line $$...$$ as inline. Keep it in the paragraph
// or list item while requesting display layout. Fenced code stays literal.
function mathLayout() {
  return (tree: Root, file: { value: string | Uint8Array }) => {
    const source = String(file.value);
    visit(tree, (node) => {
      if (node.type === "code" && node.lang === "math") node.lang = "latex";
      if (node.type === "inlineMath" && node.data && source.startsWith("$$", node.position?.start.offset)) {
        node.data.hProperties = { className: ["math-display"] };
      }
    });
  };
}

export function ResponseMarkdown({ children }: { children: string }) {
  return (
    <div className="pc-markdown">
      <Markdown
        remarkPlugins={[remarkGfm, remarkMath, mathLayout]}
        rehypePlugins={[[rehypeKatex, { trust: false, maxExpand: 500, maxSize: 20 }]]}
      >
        {mathSource(children)}
      </Markdown>
    </div>
  );
}
