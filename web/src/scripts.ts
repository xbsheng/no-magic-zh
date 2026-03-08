/**
 * 可运行脚本列表：对应仓库中的 Python 文件，通过 GitHub Raw 拉取。
 * 仓库默认分支为 main，可根据实际修改。
 */
export const GITHUB_RAW_BASE = 'https://raw.githubusercontent.com/xbsheng/no-magic-zh/main';

export interface ScriptItem {
  id: string;
  label: string;
  path: string;
  description?: string;
}

export const RUNNABLE_SCRIPTS: ScriptItem[] = [
  { id: 'microgpt', label: 'microgpt.py', path: '01-foundations/microgpt.py', description: '自回归语言模型（GPT）' },
  { id: 'microoptimizer', label: 'microoptimizer.py', path: '01-foundations/microoptimizer.py', description: '优化器对比（SGD / Momentum / Adam）' },
  { id: 'micrornn', label: 'micrornn.py', path: '01-foundations/micrornn.py', description: '微型 RNN' },
  { id: 'microbert', label: 'microbert.py', path: '01-foundations/microbert.py', description: '微型 BERT' },
  { id: 'microembedding', label: 'microembedding.py', path: '01-foundations/microembedding.py', description: '嵌入层' },
];

export function getScriptRawUrl(path: string): string {
  return `${GITHUB_RAW_BASE}/${path}`;
}
