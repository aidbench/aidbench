// @ts-check
import { defineConfig } from 'astro/config';

// Every page is rendered at build time from src/data/site.json, which `aidb site` writes.
// Publishing says where the pages are served: SITE_ORIGIN, and SITE_BASE when it is not the
// root of the host, as a project's GitHub Pages are (/aidbench). Unset, the root of any host.
export default defineConfig({
  site: process.env.SITE_ORIGIN || undefined,
  base: process.env.SITE_BASE || undefined,
  output: 'static',
  trailingSlash: 'always',
  build: {
    format: 'directory', // detector/<name>/<variant>/index.html
    inlineStylesheets: 'always', // one small stylesheet: no second request
  },
});
