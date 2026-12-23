(function () {
  const selector = ".md-content article img:not(.hero-diagram)";
  let overlay = null;

  function closeLightbox() {
    if (overlay) {
      overlay.remove();
      overlay = null;
      document.body.style.overflow = "";
    }
  }

  document.addEventListener("click", function (event) {
    const img = event.target.closest(selector);
    if (!img || img.closest("a") || img.closest("h1") || img.closest(".md-logo")) {
      return;
    }
    event.preventDefault();
    closeLightbox();
    overlay = document.createElement("div");
    overlay.className = "cs-lightbox";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", img.alt || "Image preview");

    const zoomImg = document.createElement("img");
    zoomImg.src = img.currentSrc || img.src;
    zoomImg.alt = img.alt || "";
    overlay.appendChild(zoomImg);

    overlay.addEventListener("click", closeLightbox);
    document.body.appendChild(overlay);
    document.body.style.overflow = "hidden";
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      closeLightbox();
    }
  });

  // Point the language menu at the same page in the other language; both sites share their page paths.
  function linkCurrentPage() {
    const links = Array.from(document.querySelectorAll(".md-select__link[hreflang]"));
    links.forEach(function (link) {
      link.dataset.root = link.dataset.root || link.pathname;
    });
    const root = links
      .map((link) => link.dataset.root)
      .filter((path) => location.pathname.startsWith(path))
      .sort((a, b) => b.length - a.length)[0];
    if (root) {
      links.forEach(function (link) {
        link.href = link.dataset.root + location.pathname.slice(root.length);
      });
    }
  }

  // Notebook pages: show the first lines of long code cells and unfold the rest on request, so figures stay close together.
  // A cell tagged "fold" shows only the button: plotting code that readers do not need to follow.
  function foldLongCode() {
    const zh = document.documentElement.lang.startsWith("zh");
    document.querySelectorAll(".jupyter-wrapper .jp-CodeCell .jp-Cell-inputWrapper").forEach(function (input) {
      const code = input.querySelector("pre");
      const lines = code ? code.textContent.trimEnd().split("\n").length : 0;
      const hidden = input.closest(".celltag_fold") !== null;
      if ((lines <= 15 && !hidden) || input.querySelector(".cs-code-toggle")) {
        return;
      }
      const button = document.createElement("button");
      button.type = "button";
      button.className = "cs-code-toggle";
      function setFolded(folded) {
        input.classList.toggle(hidden ? "cs-code-hidden" : "cs-code-folded", folded);
        button.setAttribute("aria-expanded", String(!folded));
        const show = hidden ? (zh ? `显示代码（${lines} 行）` : `Show the code (${lines} lines)`) : (zh ? `展开全部代码（${lines} 行）` : `Show all ${lines} lines`);
        button.textContent = folded ? show : (zh ? "收起代码" : "Show less");
      }
      button.addEventListener("click", () => setFolded(button.getAttribute("aria-expanded") === "true"));
      setFolded(true);
      input.querySelector(".jp-InputArea-editor").appendChild(button);
    });
  }

  // Instant navigation runs a plot's inline script before the Plotly library has loaded; load it, then draw the plot.
  function drawPendingPlots() {
    document.querySelectorAll(".plotly-graph-div:not(.js-plotly-plot)").forEach(function (plot) {
      const library = plot.parentElement.querySelector("script[src*='plotly']");
      const draw = plot.nextElementSibling;
      if (!library || !draw || draw.tagName !== "SCRIPT") {
        return;
      }
      const loader = document.createElement("script");
      loader.src = library.src;
      loader.addEventListener("load", function () {
        if (plot.isConnected && !plot.classList.contains("js-plotly-plot")) {
          const again = document.createElement("script");
          again.textContent = draw.textContent;
          draw.replaceWith(again);
        }
      });
      document.head.appendChild(loader);
    });
  }

  window.addEventListener("popstate", closeLightbox);
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(closeLightbox);
    document$.subscribe(linkCurrentPage);
    document$.subscribe(foldLongCode);
    document$.subscribe(drawPendingPlots);
  }
})();
