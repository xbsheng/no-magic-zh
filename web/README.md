# no-magic-zh 运行页

本仓库的浏览器运行页：React + Tailwind + Vite，通过 Pyodide 在浏览器中执行仓库内的 Python 脚本。

## 开发

使用 **pnpm** 安装依赖与构建：

```bash
pnpm install
pnpm run dev
```

## 构建与部署

```bash
pnpm run build
```

构建产物在 `dist/`。GitHub Actions 在推送到 `main` 分支时会自动用 pnpm 构建并部署到 GitHub Pages。
