(() => {
  const root = document.documentElement;
  const toggle = document.querySelector(".nav-toggle");
  const nav = document.querySelector(".chapter-nav");
  toggle?.addEventListener("click", () => {
    const open = root.classList.toggle("nav-open");
    toggle.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") { root.classList.remove("nav-open"); toggle?.setAttribute("aria-expanded", "false"); }
  });

  document.querySelectorAll(".copy-code").forEach(button => button.addEventListener("click", async () => {
    const code = button.closest(".code-block")?.querySelector("code")?.innerText || "";
    try {
      await navigator.clipboard.writeText(code);
      const old = button.textContent; button.textContent = "복사됨";
      setTimeout(() => { button.textContent = old; }, 1400);
    } catch { button.textContent = "복사 실패"; }
  }));

  document.querySelectorAll(".heading-anchor").forEach(anchor => anchor.addEventListener("click", async () => {
    if (!navigator.clipboard) return;
    try { await navigator.clipboard.writeText(anchor.href); } catch {}
  }));

  if (window.mermaid) {
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "neutral",
      fontFamily: "Pretendard, Inter, system-ui, sans-serif",
      flowchart: { htmlLabels: false, useMaxWidth: true }
    });
    window.mermaid.run({ nodes: document.querySelectorAll(".mermaid"), suppressErrors: true }).then(() => {
      // A wide diagram squeezed into the column becomes unreadable: keep at least 3/4 of its size and let the figure scroll.
      document.querySelectorAll(".diagram svg").forEach(svg => {
        const readable = (svg.viewBox.baseVal?.width || 0) * .75;
        if (svg.getBoundingClientRect().width >= readable) return;
        svg.style.minWidth = `${readable}px`;
        const figure = svg.closest(".diagram");
        if (figure.scrollWidth <= figure.clientWidth) return;
        figure.tabIndex = 0;
        figure.querySelector("figcaption")?.append(" · 옆으로 밀어 나머지 보기");
      });
    }).catch(error => {
      console.warn("Mermaid rendering failed", error);
      document.querySelectorAll("[data-diagram]").forEach(el => el.classList.add("diagram-error"));
    });
  }
})();
