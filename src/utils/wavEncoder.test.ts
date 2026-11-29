import { describe, it, expect } from 'vitest';
import { encodeChunksToWav16k } from './wavEncoder';

describe('encodeChunksToWav16k', () => {
  it('encodes 48kHz PCM chunks into valid 16kHz mono 16-bit WAV', async () => {
    // 48000 samples = 1 second at 48kHz -> should become 16000 samples (32000 bytes + 44 header)
    const chunkA = new Float32Array(24000).fill(0.25);
    const chunkB = new Float32Array(24000).fill(-0.25);
    const blob = encodeChunksToWav16k([chunkA, chunkB], 48000, 16000);

    expect(blob.type).toBe('audio/wav');
    expect(blob.size).toBe(44 + 16000 * 2);

    const buf = await blob.arrayBuffer();
    const view = new DataView(buf);
    const riff = String.fromCharCode(
      view.getUint8(0),
      view.getUint8(1),
      view.getUint8(2),
      view.getUint8(3)
    );
    const wave = String.fromCharCode(
      view.getUint8(8),
      view.getUint8(9),
      view.getUint8(10),
      view.getUint8(11)
    );
    expect(riff).toBe('RIFF');
    expect(wave).toBe('WAVE');
    expect(view.getUint32(24, true)).toBe(16000); // sample rate
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(40, true)).toBe(32000); // data byte length
  });
});
