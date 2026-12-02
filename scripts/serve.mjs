import http from "node:http";
import fs from "node:fs/promises";
import path from "node:path";
const root = process.cwd(),
  port = Number(process.env.PORT || 4173);
const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".bin": "application/octet-stream",
};
http
  .createServer(async (req, res) => {
    try {
      const url = decodeURIComponent(
        new URL(req.url, "http://localhost").pathname,
      );
      let pathname = path.resolve(
        root,
        "." + (url === "/" ? "/docs/index.html" : url),
      );
      if (!pathname.startsWith(root + path.sep)) throw Error();
      let stat = await fs.stat(pathname);
      if (stat.isDirectory()) pathname = path.join(pathname, "index.html");
      const bytes = await fs.readFile(pathname);
      res.writeHead(200, {
        "Content-Type":
          types[path.extname(pathname)] || "application/octet-stream",
        "Cache-Control": "no-cache",
      });
      res.end(bytes);
    } catch {
      res.writeHead(404);
      res.end("Not found");
    }
  })
  .listen(port, "127.0.0.1", () =>
    console.log(`Word2Vec Playground: http://127.0.0.1:${port}/docs/`),
  );
