import js from "@eslint/js";
import html from "eslint-plugin-html";
import globals from "globals";

export default [
  {
    files: ["eslint.config.mjs"],
    languageOptions: { ecmaVersion: "latest", sourceType: "module" },
    rules: js.configs.recommended.rules,
  },
  {
    files: ["smoke.mjs"],
    languageOptions: { ecmaVersion: "latest", sourceType: "module", globals: globals.node },
    rules: js.configs.recommended.rules,
  },
  {
    files: ["tapo/web/*.html"],
    plugins: { html },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
      globals: {
        ...globals.browser,
        // pages.py fills these in before serving live.html.
        __CAMS__: "readonly",
        __TILELOG__: "readonly",
        __OVERLAY__: "readonly",
        __RECOGNITION__: "readonly",
        __DISPLAY__: "readonly",
        // every page inlines shared.js ahead of its own script
        __SHARED_JS__: "readonly",
        iconNode: "readonly",
        setIcon: "readonly",
      },
    },
    rules: js.configs.recommended.rules,
  },
];
