// Shared by every page, inlined ahead of the page's own script.
function iconNode(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'i');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}

// An icon says nothing to a screen reader or a hovering mouse, so both get the label.
function setIcon(button, name, label) {
  if (button.dataset.icon !== name) {
    // Changed in place: the drawing is what was clicked, and once it is taken out of the
    // page that click no longer looks like one on a button to anything around it.
    const drawn = button.querySelector('use');
    if (drawn) drawn.setAttribute('href', '#i-' + name);
    else button.append(iconNode(name));
    button.dataset.icon = name;
  }
  button.title = label;
  button.setAttribute('aria-label', label);
}

// Menus are <details>: one open at a time, closed by a click elsewhere or Escape.
document.addEventListener('click', event => {
  for (const menu of document.querySelectorAll('details.menu[open]')) {
    if (!menu.contains(event.target)) menu.open = false;
  }
});
document.addEventListener('keydown', event => {
  const menu = event.key === 'Escape' && document.querySelector('details.menu[open]');
  if (!menu) return;
  menu.open = false;
  menu.querySelector('summary').focus();
  event.stopImmediatePropagation();
}, true);
