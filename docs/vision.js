const regions = document.getElementById("regions");
const tokens = document.getElementById("tokens");
const poolResult = document.getElementById("pool-result");
const regionButtons = [];
const outputTokens = [];

function selectRegion(index) {
  regionButtons.forEach((button, position) => {
    button.setAttribute("aria-pressed", String(position === index));
    outputTokens[position].classList.toggle("selected", position === index);
  });
  poolResult.textContent = `Region ${index + 1} → token ${index + 1}`;
}

for (let index = 0; index < 64; index++) {
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-label", `Patch group, row ${Math.floor(index / 8) + 1}, column ${index % 8 + 1}`);
  button.addEventListener("click", () => selectRegion(index));
  const token = document.createElement("i");
  regions.append(button);
  tokens.append(token);
  regionButtons.push(button);
  outputTokens.push(token);
}
selectRegion(27);

document.querySelectorAll(".patch-ruler").forEach(ruler => {
  for (let index = 1; index <= 24; index++) {
    const tick = document.createElement("span");
    if (index % 3 === 0) tick.textContent = index;
    ruler.append(tick);
  }
});

const stages = [...document.querySelectorAll(".vision-route button")];

function showVisionStage(active) {
  for (const stage of stages) {
    const selected = stage === active;
    stage.setAttribute("aria-pressed", String(selected));
    document.getElementById(stage.getAttribute("aria-controls")).hidden = !selected;
  }
}

for (const stage of stages) {
  stage.addEventListener("click", () => showVisionStage(stage));
}

function revealVisionSection() {
  const target = document.getElementById(location.hash.slice(1));
  const stage = stages.find(button => button.getAttribute("aria-controls") === target?.id);
  if (stage) showVisionStage(stage);
  const reference = target?.closest(".vision-reference");
  if (reference) reference.open = true;
  if (stage || reference) target.scrollIntoView();
}

window.addEventListener("hashchange", revealVisionSection);
revealVisionSection();

const budgetButtons = [...document.querySelectorAll("[data-budget]")];
const budgetGrid = document.getElementById("budget-grid");
const budgetResult = document.getElementById("budget-result");
const gridSizes = {
  70: { square: [8, 8], wide: [13, 5], tall: [4, 14] },
  140: { square: [11, 11], wide: [19, 7], tall: [6, 20] },
  280: { square: [16, 16], wide: [27, 10], tall: [9, 28] },
};
const aspectButtons = [...document.querySelectorAll("[data-aspect]")];
let selectedBudget = 280;
let selectedAspect = "square";

function renderBudget() {
  const [width, height] = gridSizes[selectedBudget][selectedAspect];
  const count = width * height;
  budgetGrid.style.setProperty("--grid-size", width);
  budgetGrid.replaceChildren(...Array.from({ length: count }, () => document.createElement("span")));
  budgetResult.textContent = `Resized image: ${width * 48} × ${height * 48} pixels → patch grid: ${width * 3} × ${height * 3} → token grid: ${width} × ${height} = ${count} valid tokens · ${selectedBudget - count} padding slots`;
}
budgetButtons.forEach(button => button.addEventListener("click", () => {
  selectedBudget = Number(button.dataset.budget);
  budgetButtons.forEach(option => option.setAttribute("aria-pressed", String(option === button)));
  renderBudget();
}));
aspectButtons.forEach(button => button.addEventListener("click", () => {
  selectedAspect = button.dataset.aspect;
  aspectButtons.forEach(option => option.setAttribute("aria-pressed", String(option === button)));
  renderBudget();
}));
renderBudget();
