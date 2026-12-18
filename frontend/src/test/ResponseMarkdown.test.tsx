import { cleanup, render } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ResponseMarkdown } from "../components/ResponseMarkdown";

afterEach(cleanup);

it("renders warehouse calculations in prose and lists without consuming prices", () => {
  const source = String.raw`### Warehouse

At ₹350 each, $5 and $10.50 are unrelated prices. Damage is $800 \times 15% = 120$ and \(800-120=680\).

1. Reserve $680 \times 25\% = 170$.
2. Sell $$680-170=510$$ items.

\[
510 \times 350 = 178{,}500
\]

**Total** ₹178,500. ~~$25~~`;
  const { container } = render(<ResponseMarkdown>{source}</ResponseMarkdown>);
  expect(container.querySelectorAll(".katex")).toHaveLength(5);
  expect(container.querySelectorAll("li .katex")).toHaveLength(2);
  expect(container.querySelectorAll(".katex-display")).toHaveLength(2);
  expect(container.querySelector("annotation")?.textContent).toBe("800 \\times 15\\% = 120");
  expect(container).toHaveTextContent("₹350 each, $5 and $10.50");
  expect(container).toHaveTextContent("₹178,500");
  expect(container.querySelector("del")).toHaveTextContent("$25");
});

it("leaves code literal, handles malformed math and rejects trusted HTML", () => {
  const code = String.raw`\(\frac{1}{2}\) + $a$ + 15%`;
  const source = [
    "`"+code+"`",
    "```latex", code, "```",
    "```math", code, "```",
    String.raw`Bad $\frac{1}{$ then $x+1$ and $\htmlClass{injected}{x}$`,
    "<script>alert(1)</script>",
  ].join("\n");
  const { container } = render(<ResponseMarkdown>{source}</ResponseMarkdown>);
  expect(container.querySelectorAll("code")).toHaveLength(3);
  for (const element of container.querySelectorAll("code")) expect(element.textContent?.trim()).toBe(code);
  expect(container.querySelector(".katex-error")).toBeInTheDocument();
  expect(container.querySelector("annotation")).toHaveTextContent("x+1");
  expect(container.querySelector("script, .injected")).toBeNull();
});
