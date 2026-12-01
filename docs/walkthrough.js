(() => {
const routes = {
  text: [["Text"], ["Tokenizer", "#pipeline"]],
  image: [["Image"], ["Make patches", "pipeline.html#prepare"], ["Vision encoder", "#vision"]],
  video: [["Video"], ["Extract frames", "pipeline.html#prepare"], ["Make patches", "pipeline.html#prepare"], ["Vision encoder", "#vision"]],
  audio: [["Audio"], ["Log-mel features", "pipeline.html#prepare"], ["Audio encoder", "#audio"]],
};
const route = document.getElementById("route");
if (!route) return;
const inputButtons = [...document.querySelectorAll("[data-input]")];

function selectInput(button) {
  for (const option of inputButtons) {
    option.setAttribute("aria-pressed", String(option === button));
  }
  const path = [...routes[button.dataset.input], ["Shared backbone", "#backbone"], ["768-value embedding"]];
  route.setAttribute("aria-label", button.textContent + " route");
  route.replaceChildren(...path.map(([label, href]) => {
    const item = document.createElement("li");
    const stage = document.createElement(href ? "a" : "span");
    if (href) stage.href = href;
    stage.textContent = label;
    item.append(stage);
    return item;
  }));
}

for (const button of inputButtons) {
  button.addEventListener("click", () => selectInput(button));
}
})();

document.querySelectorAll(".flow-explorer").forEach(explorer => {
  const buttons = [...explorer.querySelectorAll(".flow-steps button")];
  buttons.forEach(button => button.addEventListener("click", () => {
    buttons.forEach(option => {
      const selected = option === button;
      option.setAttribute("aria-pressed", String(selected));
      document.getElementById(option.getAttribute("aria-controls")).hidden = !selected;
    });
  }));
});

function revealReference() {
  const target = document.getElementById(location.hash.slice(1));
  const reference = target?.closest(".reference-item");
  if (reference) {
    reference.open = true;
    target.scrollIntoView();
  }
}
window.addEventListener("hashchange", revealReference);
revealReference();
