// @ts-check
import { defineConfig } from 'astro/config';

// Every page is rendered at build time from src/data/site.json, which `aidb site` writes.
export default defineConfig({
  output: 'static',
  trailingSlash: 'always',
  build: {
    format: 'directory', // detector/<name>/<variant>/index.html
    inlineStylesheets: 'always', // one small stylesheet: no second request
  },
});
