/**
 * Pyodide 加载与执行：在浏览器中运行 Python 并捕获 stdout/stderr。
 * 通过 CDN 动态加载 Pyodide，不打包进 bundle。
 */

const PYODIDE_CDN = 'https://cdn.jsdelivr.net/pyodide/v0.27.0/full/pyodide.js';

export type RunResult = {
  stdout: string;
  stderr: string;
  error?: string;
};

interface PyodideInstance {
  runPythonAsync: (code: string) => Promise<void>;
  setStdout: (opts: { batched?: (s: string) => void }) => void;
  setStderr: (opts: { batched?: (s: string) => void }) => void;
}

declare global {
  interface Window {
    loadPyodide: () => Promise<PyodideInstance>;
  }
}

let pyodideInstance: PyodideInstance | null = null;

function loadPyodideScript(): Promise<void> {
  return new Promise((resolve, reject) => {
    if (typeof window.loadPyodide === 'function') {
      resolve();
      return;
    }
    const script = document.createElement('script');
    script.src = PYODIDE_CDN;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error('Failed to load Pyodide script'));
    document.head.appendChild(script);
  });
}

async function getPyodide(): Promise<PyodideInstance> {
  if (pyodideInstance) return pyodideInstance;
  await loadPyodideScript();
  pyodideInstance = await window.loadPyodide();
  return pyodideInstance;
}

/**
 * 加载 Pyodide 运行时（仅首次会下载 WASM）。
 */
export async function loadPyodide(): Promise<void> {
  await getPyodide();
}

/**
 * 执行 Python 代码并返回 stdout、stderr 及可能的错误信息。
 */
export async function runPythonCode(code: string): Promise<RunResult> {
  const pyodide = await getPyodide();
  const stdoutBuf: string[] = [];
  const stderrBuf: string[] = [];

  pyodide.setStdout({ batched: (s) => stdoutBuf.push(s) });
  pyodide.setStderr({ batched: (s) => stderrBuf.push(s) });

  try {
    await pyodide.runPythonAsync(code);
    return {
      stdout: stdoutBuf.join(''),
      stderr: stderrBuf.join(''),
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      stdout: stdoutBuf.join(''),
      stderr: stderrBuf.join(''),
      error: message,
    };
  }
}
