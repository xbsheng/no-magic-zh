import type { ScriptItem } from '../scripts';

type Props = {
  scripts: ScriptItem[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  loading?: boolean;
};

export function CodeSelector({ scripts, selectedId, onSelect, loading }: Props) {
  return (
    <div className="flex flex-col gap-2">
      <select
        className="w-full rounded-xl border border-slate-200 bg-white px-4 py-3 font-medium text-slate-800 shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
        value={selectedId ?? ''}
        onChange={(e) => onSelect(e.target.value)}
        disabled={loading}
      >
        <option value="">-- 请选择脚本 --</option>
        {scripts.map((s) => (
          <option key={s.id} value={s.id}>
            {s.label} {s.description ? ` · ${s.description}` : ''}
          </option>
        ))}
      </select>
    </div>
  );
}
