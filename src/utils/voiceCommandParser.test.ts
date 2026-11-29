import { describe, it, expect } from 'vitest';
import { parseVoiceLabelCommand } from './voiceCommandParser';

describe('parseVoiceLabelCommand', () => {
  it('parses Chinese positive naming commands and maps common nouns to YOLO English labels', () => {
    const res1 = parseVoiceLabelCommand('记住这是中性笔。');
    expect(res1).not.toBeNull();
    expect(res1?.className).toBe('pen');
    expect(res1?.displayLabel).toBe('中性笔');
    expect(res1?.isNegative).toBe(false);

    const res2 = parseVoiceLabelCommand('这是我的蓝牙耳机');
    expect(res2?.className).toBe('earphone');
    expect(res2?.isNegative).toBe(false);
  });

  it('parses Chinese negative exclusion commands as hard negatives', () => {
    const res = parseVoiceLabelCommand('这不是刀！');
    expect(res).not.toBeNull();
    expect(res?.className).toBe('knife');
    expect(res?.displayLabel).toBe('刀');
    expect(res?.isNegative).toBe(true);
  });

  it('parses custom English and Chinese labels cleanly', () => {
    const res1 = parseVoiceLabelCommand('this is a Rubik cube');
    expect(res1?.className).toBe('rubik cube');
    expect(res1?.isNegative).toBe(false);

    const res2 = parseVoiceLabelCommand('排除牙刷');
    expect(res2?.className).toBe('toothbrush');
    expect(res2?.isNegative).toBe(true);
  });

  it('ignores unrelated chatter', () => {
    expect(parseVoiceLabelCommand('今天天气真好')).toBeNull();
    expect(parseVoiceLabelCommand('')).toBeNull();
  });
});
