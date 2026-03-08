import { useCallback, useEffect, useState } from 'react';
import { CodeSelector } from './components/CodeSelector';
import { OutputPanel } from './components/OutputPanel';
import { loadPyodide, runPythonCode, type RunResult } from './pyodide/runner';
import { getScriptRawUrl, RUNNABLE_SCRIPTS } from './scripts';

export default function App() {
  const [pyodideReady, setPyodideReady] = useState(false);
  const [pyodideError, setPyodideError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [code, setCode] = useState<string>('');
  const [codeLoadError, setCodeLoadError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RunResult | null>(null);

  useEffect(() => {
    let cancelled = false;
    setPyodideError(null);
    loadPyodide()
      .then(() => {
        if (!cancelled) setPyodideReady(true);
      })
      .catch((err) => {
        if (!cancelled) setPyodideError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selectedScript = selectedId ? RUNNABLE_SCRIPTS.find((s) => s.id === selectedId) : null;

  useEffect(() => {
    if (!selectedScript) {
      setCode('');
      setCodeLoadError(null);
      return;
    }
    setCodeLoadError(null);
    const url = getScriptRawUrl(selectedScript.path);
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.text();
      })
      .then((text) => setCode(text))
      .catch((err) => setCodeLoadError(err instanceof Error ? err.message : String(err)));
  }, [selectedScript]);

  const handleRun = useCallback(async () => {
    if (!code.trim()) return;
    setRunning(true);
    setResult(null);
    try {
      const runResult = await runPythonCode(code);
      setResult(runResult);
    } catch (err) {
      setResult({
        stdout: '',
        stderr: '',
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setRunning(false);
    }
  }, [code]);

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 via-slate-50 to-slate-100 dark:from-slate-950 dark:via-slate-900 dark:to-slate-950">
      {/* Header */}
      <header className="border-b border-slate-200/80 bg-white/80 backdrop-blur-sm dark:border-slate-700/50 dark:bg-slate-900/80">
        <div className="mx-auto max-w-5xl px-4 py-6 sm:px-6 lg:px-8">
          <div className="flex items-baseline gap-3">
            <h1 className="font-semibold tracking-tight text-slate-900 dark:text-white text-2xl sm:text-3xl">
              no-magic-zh
            </h1>
            <span className="rounded-full bg-brand-100 px-2.5 py-0.5 font-medium text-brand-700 text-xs dark:bg-brand-900/40 dark:text-brand-300">
              运行页
            </span>
          </div>
          <p className="mt-2 text-slate-600 dark:text-slate-400 text-sm max-w-xl">
            在浏览器中运行本仓库的 Python 脚本，基于 Pyodide，无需后端。
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8">
        {/* Pyodide 状态提示 */}
        {!pyodideReady && !pyodideError && (
          <div className="mb-8 flex items-center gap-3 rounded-xl border border-brand-200 bg-brand-50/80 px-4 py-3 dark:border-brand-800 dark:bg-brand-900/20">
            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-brand-500" />
            <p className="text-sm text-brand-800 dark:text-brand-200">
              正在加载 Pyodide 运行时（首次约需下载数 MB，请稍候）…
            </p>
          </div>
        )}

        {pyodideError && (
          <div className="mb-8 rounded-xl border border-red-200 bg-red-50 px-4 py-3 dark:border-red-800 dark:bg-red-900/20">
            <p className="text-sm font-medium text-red-800 dark:text-red-200">Pyodide 加载失败</p>
            <p className="mt-1 text-sm text-red-700 dark:text-red-300">{pyodideError}</p>
          </div>
        )}

        <div className="space-y-8">
          {/* 脚本选择卡片 */}
          <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-card dark:border-slate-700/50 dark:bg-slate-800/50 dark:shadow-none">
            <h2 className="mb-4 font-medium text-slate-800 dark:text-slate-200 text-sm uppercase tracking-wider">
              选择脚本
            </h2>
            <CodeSelector
              scripts={RUNNABLE_SCRIPTS}
              selectedId={selectedId}
              onSelect={(id) => setSelectedId(id || null)}
              loading={!pyodideReady}
            />
            {codeLoadError && (
              <p className="mt-3 text-sm text-red-600 dark:text-red-400">拉取代码失败：{codeLoadError}</p>
            )}
          </section>

          {/* 代码预览 */}
          {code && (
            <section className="rounded-2xl border border-slate-200/80 bg-white overflow-hidden shadow-card dark:border-slate-700/50 dark:bg-slate-800/50 dark:shadow-none">
              <div className="border-b border-slate-200/80 bg-slate-50/80 px-4 py-3 dark:border-slate-700/50 dark:bg-slate-800/80">
                <span className="font-mono text-slate-600 dark:text-slate-400 text-xs font-medium">
                  {selectedScript?.label ?? '代码预览'}
                </span>
              </div>
              <div className="max-h-72 overflow-auto p-4">
                <pre className="font-mono text-slate-700 dark:text-slate-300 text-xs leading-relaxed whitespace-pre">
                  <code>{code}</code>
                </pre>
              </div>
            </section>
          )}

          {/* 运行按钮 */}
          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={handleRun}
              disabled={!pyodideReady || !code.trim() || running}
              className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 font-medium text-white shadow-md transition hover:bg-brand-700 focus:outline-none focus:ring-2 focus:ring-brand-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50"
            >
              {running ? (
                <>
                  <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-white border-t-transparent" />
                  运行中…
                </>
              ) : (
                <>
                  <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden>
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  运行
                </>
              )}
            </button>
            {selectedScript?.description && (
              <p className="text-slate-500 dark:text-slate-400 text-sm">
                {selectedScript.description}
              </p>
            )}
          </div>

          {/* 运行结果 */}
          <section className="rounded-2xl border border-slate-200/80 bg-white overflow-hidden shadow-card dark:border-slate-700/50 dark:bg-slate-800/50 dark:shadow-none">
            <div className="border-b border-slate-200/80 bg-slate-50/80 px-4 py-3 dark:border-slate-700/50 dark:bg-slate-800/80">
              <h2 className="font-medium text-slate-800 dark:text-slate-200 text-sm uppercase tracking-wider">
                运行结果
              </h2>
            </div>
            <div className="p-4">
              <OutputPanel result={result} running={running} />
            </div>
          </section>
        </div>

        <footer className="mt-16 border-t border-slate-200/80 pt-8 dark:border-slate-700/50">
          <p className="text-slate-500 dark:text-slate-400 text-xs">
            Python 在浏览器中通过 <a href="https://pyodide.org/" target="_blank" rel="noopener noreferrer" className="text-brand-600 hover:underline dark:text-brand-400">Pyodide</a> 运行。
            代码从 GitHub 仓库拉取，执行在本地完成，不会上传到任何服务器。
          </p>
        </footer>
      </main>
    </div>
  );
}
