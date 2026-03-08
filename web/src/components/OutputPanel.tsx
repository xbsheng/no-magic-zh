import type { RunResult } from '../pyodide/runner';

type Props = {
  result: RunResult | null;
  running: boolean;
};

export function OutputPanel({ result, running }: Props) {
  if (running) {
    return (
      <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50/80 px-4 py-5 dark:border-slate-600 dark:bg-slate-800/50">
        <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-brand-500 border-t-transparent" />
        <p className="font-medium text-slate-600 dark:text-slate-400 text-sm">正在运行…</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/50 px-4 py-8 text-center dark:border-slate-600 dark:bg-slate-800/30">
        <p className="text-slate-500 dark:text-slate-400 text-sm">
          选择脚本并点击「运行」后，stdout / stderr 将显示在这里。
        </p>
      </div>
    );
  }

  const hasOutput = result.stdout.length > 0 || result.stderr.length > 0 || result.error;

  return (
    <div className="flex flex-col gap-0 overflow-hidden rounded-xl border border-slate-200 dark:border-slate-600">
      {result.error && (
        <div className="border-b border-red-200/80 bg-red-50/80 px-4 py-3 dark:border-red-900/50 dark:bg-red-900/20">
          <p className="font-medium text-red-800 dark:text-red-200 text-xs uppercase tracking-wider">错误</p>
          <pre className="mt-2 font-mono overflow-x-auto whitespace-pre-wrap break-words text-red-700 text-sm dark:text-red-300">
            {result.error}
          </pre>
        </div>
      )}
      {result.stderr.length > 0 && (
        <div className="border-b border-amber-200/80 bg-amber-50/80 px-4 py-3 dark:border-amber-900/50 dark:bg-amber-900/20">
          <p className="font-medium text-amber-800 dark:text-amber-200 text-xs uppercase tracking-wider">stderr</p>
          <pre className="mt-2 font-mono overflow-x-auto whitespace-pre-wrap break-words text-amber-800 text-sm dark:text-amber-200">
            {result.stderr}
          </pre>
        </div>
      )}
      {(result.stdout.length > 0 || !hasOutput) && (
        <div className="bg-slate-50/80 px-4 py-3 dark:bg-slate-800/50">
          <p className="font-medium text-slate-600 dark:text-slate-400 text-xs uppercase tracking-wider">stdout</p>
          <pre className="mt-2 font-mono overflow-x-auto whitespace-pre-wrap break-words text-slate-700 text-sm dark:text-slate-300">
            {result.stdout || '(无输出)'}
          </pre>
        </div>
      )}
    </div>
  );
}
