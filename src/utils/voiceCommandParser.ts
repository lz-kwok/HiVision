export interface ParsedVoiceCommand {
  className: string;
  displayLabel: string;
  isNegative: boolean;
  isStopCommand?: boolean;
  rawText: string;
}

// Common Chinese spoken object names -> clean YOLO English class names
const CN_TO_EN_CLASS: Record<string, string> = {
  '笔': 'pen',
  '中性笔': 'pen',
  '签字笔': 'pen',
  '圆珠笔': 'pen',
  '钢笔': 'pen',
  '铅笔': 'pencil',
  '眼镜': 'glasses',
  '墨镜': 'sunglasses',
  '太阳镜': 'sunglasses',
  '手表': 'watch',
  '杯子': 'cup',
  '水杯': 'cup',
  '咖啡杯': 'coffee cup',
  '马克杯': 'mug',
  '瓶子': 'bottle',
  '水瓶': 'water bottle',
  '矿泉水': 'water bottle',
  '手机': 'cell phone',
  '耳机': 'earphone',
  '蓝牙耳机': 'earphone',
  '头戴耳机': 'headphones',
  '充电器': 'charger',
  '充电头': 'charger',
  '数据线': 'cable',
  '充电线': 'cable',
  '钥匙': 'keys',
  '鼠标': 'mouse',
  '键盘': 'keyboard',
  '笔记本': 'notebook',
  '笔记本电脑': 'laptop',
  '电脑': 'laptop',
  '书': 'book',
  '书本': 'book',
  '遥控器': 'remote',
  '纸巾': 'tissue',
  '剪刀': 'scissors',
  '刀': 'knife',
  '小刀': 'knife',
  '牙刷': 'toothbrush',
  '钱包': 'wallet',
  '卡': 'card',
  '门禁卡': 'card',
  'U盘': 'usb drive',
  'u盘': 'usb drive',
  '优盘': 'usb drive',
  '平板': 'tablet',
  '胶带': 'tape',
  '订书机': 'stapler',
};

function cleanSpokenLabel(raw: string): string {
  return raw
    .replace(/[。，、！？!?,.\s]+$/g, '')
    .replace(/^(一个|一支|一把|一块|一只|一台|一部|我的|这个|那个|a |an |the |my )/i, '')
    .trim();
}

/**
 * Parse natural spoken Chinese/English naming or exclusion commands for multimodal capture.
 * Examples:
 *  - "记住这是中性笔" -> { className: 'pen', displayLabel: '中性笔', isNegative: false }
 *  - "这是我的耳机"   -> { className: 'earphone', displayLabel: '耳机', isNegative: false }
 *  - "这不是刀"       -> { className: 'knife', displayLabel: '刀', isNegative: true }
 *  - "排除牙刷"       -> { className: 'toothbrush', displayLabel: '牙刷', isNegative: true }
 */
export function parseVoiceLabelCommand(text: string): ParsedVoiceCommand | null {
  const trimmed = (text || '').trim();
  if (!trimmed || trimmed.length < 2) return null;

  // 0. Check stop auto-capture command
  if (/^(?:停止|停|结束|暂停|stop)(?:采集|跟踪|录制)?[。！!.]*$/i.test(trimmed)) {
    return {
      className: '',
      displayLabel: '',
      isNegative: false,
      isStopCommand: true,
      rawText: trimmed,
    };
  }

  // 1. Check negative exclusion patterns first (so "这不是刀" doesn't match "这是刀")
  const negPatterns = [
    /(?:这|它|那个|这个)?不是(.+)/i,
    /(?:排除|去掉|非)(.+)/i,
    /(?:not\s+(?:a\s+|an\s+)?|exclude\s+)(.+)/i,
  ];
  for (const re of negPatterns) {
    const m = trimmed.match(re);
    if (m && m[1]) {
      const label = cleanSpokenLabel(m[1]);
      if (label.length >= 1 && label.length <= 24) {
        const mapped = CN_TO_EN_CLASS[label] || label.toLowerCase();
        return {
          className: mapped,
          displayLabel: label,
          isNegative: true,
          rawText: trimmed,
        };
      }
    }
  }

  // 2. Check positive naming patterns
  const posPatterns = [
    /(?:记住|标定|标记|标注|命名)?(?:这|它|这个|那个)?(?:是|叫|为|成)(.+)/i,
    /(?:记住|标成|标为|命名为|采集)(.+)/i,
    /(?:this\s+is\s+(?:a\s+|an\s+|my\s+)?|label\s+(?:as\s+)?|remember\s+)(.+)/i,
  ];
  for (const re of posPatterns) {
    const m = trimmed.match(re);
    if (m && m[1]) {
      const label = cleanSpokenLabel(m[1]);
      if (label.length >= 1 && label.length <= 24) {
        const mapped = CN_TO_EN_CLASS[label] || label.toLowerCase();
        return {
          className: mapped,
          displayLabel: label,
          isNegative: false,
          rawText: trimmed,
        };
      }
    }
  }

  return null;
}
