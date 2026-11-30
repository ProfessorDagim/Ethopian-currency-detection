/**
 * Ethiopian Birr AI - Bilingual Speech Engine (English & Amharic)
 * Supports Web Speech API for English and bundled Web Audio API clips
 * (with HTMLAudio and speechSynthesis fallbacks) for reliable cross-browser Amharic.
 */
(function (global) {
  'use strict';

  const STORAGE_KEY = 'birr_voice_lang';
  const SINGLE_NOTE_AMOUNTS = new Set([5, 10, 50, 100, 200]);
  const PRELOAD_KEYS = [
    's_5', 's_10', 's_50', 's_100', 's_200',
    'p_none', 'p_total', 'p_birr', 'p_note_one', 'p_notes_many',
    'n_0', 'n_1', 'n_2', 'n_3', 'n_4', 'n_5', 'n_6', 'n_7', 'n_8', 'n_9',
    'n_10', 'n_10p', 'n_20', 'n_30', 'n_40', 'n_50', 'n_60', 'n_70', 'n_80', 'n_90',
    'n_100', 'n_1000'
  ];

  const AM_TEXT_MAP = {
    0: 'ዜሮ', 1: 'አንድ', 2: 'ሁለት', 3: 'ሦስት', 4: 'አራት',
    5: 'አምስት', 6: 'ስድስት', 7: 'ሰባት', 8: 'ስምንት', 9: 'ዘጠኝ',
    10: 'አሥር', 20: 'ሃያ', 30: 'ሠላሳ', 40: 'አርባ', 50: 'ሃምሳ',
    60: 'ስልሳ', 70: 'ሰባ', 80: 'ሰማንያ', 90: 'ዘጠና'
  };

  let currentLang = loadSavedLanguage();
  let audioBasePath = './audio/am';
  let audioCtx = null;
  let playToken = 0;
  let activeSources = [];
  let activeHtmlAudio = null;
  let preloadStarted = false;
  let speakingListeners = [];

  const bufferCache = new Map();
  const loadingPromises = new Map();

  function loadSavedLanguage() {
    try {
      const saved = global.localStorage && global.localStorage.getItem(STORAGE_KEY);
      return saved === 'am' ? 'am' : 'en';
    } catch (_) {
      return 'en';
    }
  }

  function saveLanguage(lang) {
    try {
      if (global.localStorage) {
        global.localStorage.setItem(STORAGE_KEY, lang);
      }
    } catch (_) {
      // Ignore storage failures in restricted contexts
    }
  }

  function setSpeakingState(isSpeaking) {
    for (const cb of speakingListeners) {
      try {
        cb(isSpeaking, currentLang);
      } catch (_) {
        // Keep listener dispatch resilient
      }
    }
  }

  function getAudioContext() {
    if (audioCtx) return audioCtx;
    const Ctx = global.AudioContext || global.webkitAudioContext;
    if (!Ctx) return null;
    audioCtx = new Ctx();
    return audioCtx;
  }

  /**
   * Resume AudioContext inside a user gesture so mobile Safari/Chrome
   * permit auto-announcements during live camera detection.
   */
  function unlockAudio() {
    const ctx = getAudioContext();
    if (ctx && ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
  }

  function numberToAmharicClips(num) {
    const n = Math.max(0, Math.round(Number(num) || 0));
    if (n === 0) return ['n_0'];
    if (n <= 10) return [`n_${n}`];
    if (n < 20) return ['n_10p', `n_${n - 10}`];
    if (n < 100) {
      const tens = Math.floor(n / 10) * 10;
      const rem = n % 10;
      return rem > 0 ? [`n_${tens}`, `n_${rem}`] : [`n_${tens}`];
    }
    if (n < 1000) {
      const hundreds = Math.floor(n / 100);
      const rem = n % 100;
      const out = [`n_${hundreds}`, 'n_100'];
      return rem > 0 ? out.concat(numberToAmharicClips(rem)) : out;
    }
    if (n < 1000000) {
      const thousands = Math.floor(n / 1000);
      const rem = n % 1000;
      const out = numberToAmharicClips(thousands).concat(['n_1000']);
      return rem > 0 ? out.concat(numberToAmharicClips(rem)) : out;
    }
    const millions = Math.floor(n / 1000000);
    const rem = n % 1000000;
    const out = numberToAmharicClips(millions).concat(['n_1000000']);
    return rem > 0 ? out.concat(numberToAmharicClips(rem)) : out;
  }

  function numberToAmharicText(num) {
    const n = Math.max(0, Math.round(Number(num) || 0));
    if (n <= 10) return AM_TEXT_MAP[n];
    if (n < 20) return `አሥራ ${AM_TEXT_MAP[n - 10]}`;
    if (n < 100) {
      const tens = Math.floor(n / 10) * 10;
      const rem = n % 10;
      return rem > 0 ? `${AM_TEXT_MAP[tens]} ${AM_TEXT_MAP[rem]}` : AM_TEXT_MAP[tens];
    }
    if (n < 1000) {
      const hundreds = Math.floor(n / 100);
      const rem = n % 100;
      const base = `${AM_TEXT_MAP[hundreds]} መቶ`;
      return rem > 0 ? `${base} ${numberToAmharicText(rem)}` : base;
    }
    if (n < 1000000) {
      const thousands = Math.floor(n / 1000);
      const rem = n % 1000;
      const base = `${numberToAmharicText(thousands)} ሺህ`;
      return rem > 0 ? `${base} ${numberToAmharicText(rem)}` : base;
    }
    const millions = Math.floor(n / 1000000);
    const rem = n % 1000000;
    const base = `${numberToAmharicText(millions)} ሚሊዮን`;
    return rem > 0 ? `${base} ${numberToAmharicText(rem)}` : base;
  }

  function getAmharicSequence(val, count) {
    const total = Math.max(0, Math.round(Number(val) || 0));
    const notes = Math.max(0, Math.round(Number(count) || 0));

    if (total <= 0) {
      return ['p_none'];
    }
    if (notes === 1 && SINGLE_NOTE_AMOUNTS.has(total)) {
      return [`s_${total}`];
    }

    const seq = ['p_total'].concat(numberToAmharicClips(total), ['p_birr']);
    if (notes === 1) {
      seq.push('_pause_', 'p_note_one');
    } else if (notes > 1) {
      seq.push('_pause_');
      seq.push(...numberToAmharicClips(notes), 'p_notes_many');
    }
    return seq;
  }

  function buildAmharicText(val, count) {
    const total = Math.max(0, Math.round(Number(val) || 0));
    const notes = Math.max(0, Math.round(Number(count) || 0));
    if (total <= 0) return 'ምንም የብር ኖት አልተገኘም።';
    const amountText = numberToAmharicText(total);
    if (notes === 1) return `ጠቅላላ ${amountText} ብር፣ አንድ ኖት ተገኝቷል።`;
    if (notes > 1) return `ጠቅላላ ${amountText} ብር፣ ${numberToAmharicText(notes)} ኖቶች ተገኝተዋል።`;
    return `ጠቅላላ ${amountText} ብር።`;
  }

  function buildEnglishText(val, count) {
    const total = Math.max(0, Math.round(Number(val) || 0));
    const notes = Math.max(0, Math.round(Number(count) || 0));
    if (total <= 0) return 'No Ethiopian Birr banknotes detected.';
    return `Total detected: ${total} Ethiopian Birr, with ${notes} ${notes === 1 ? 'note' : 'notes'}.`;
  }

  /**
   * Strip MP3 decoder encoder-padding silence so concatenated Amharic words flow naturally.
   */
  function trimDecodedBuffer(ctx, buf, key) {
    const data = buf.getChannelData(0);
    const sr = buf.sampleRate;
    const isFinalPhrase = key.startsWith('s_') || key.startsWith('p_note') || key === 'p_none';

    const startThresh = 0.008;
    const endThresh = isFinalPhrase ? 0.0015 : 0.003;

    let startIdx = 0;
    while (startIdx < data.length && Math.abs(data[startIdx]) < startThresh) {
      startIdx++;
    }

    let endIdx = data.length - 1;
    while (endIdx > startIdx && Math.abs(data[endIdx]) < endThresh) {
      endIdx--;
    }

    const padStart = Math.round(sr * (isFinalPhrase ? 0.015 : 0.006));
    const padEnd = Math.round(sr * (isFinalPhrase ? 0.090 : 0.018));
    const sliceStart = Math.max(0, startIdx - padStart);
    const sliceEnd = Math.min(data.length, endIdx + padEnd);
    const length = Math.max(1, sliceEnd - sliceStart);

    const out = ctx.createBuffer(1, length, sr);
    const outData = out.getChannelData(0);
    outData.set(data.subarray(sliceStart, sliceStart + length));

    const fadeSamples = Math.min(Math.round(sr * 0.004), Math.floor(length / 4));
    for (let i = 0; i < fadeSamples; i++) {
      const gain = i / fadeSamples;
      outData[i] *= gain;
      outData[length - 1 - i] *= gain;
    }

    return out;
  }

  async function loadAmharicClip(key) {
    if (bufferCache.has(key)) {
      return bufferCache.get(key);
    }
    if (loadingPromises.has(key)) {
      return loadingPromises.get(key);
    }

    const ctx = getAudioContext();
    if (!ctx) {
      throw new Error('Web Audio API unavailable');
    }

    const promise = fetch(`${audioBasePath}/${key}.mp3`)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch ${key}.mp3 (${res.status})`);
        return res.arrayBuffer();
      })
      .then((ab) => ctx.decodeAudioData(ab))
      .then((decoded) => {
        const trimmed = trimDecodedBuffer(ctx, decoded, key);
        bufferCache.set(key, trimmed);
        loadingPromises.delete(key);
        return trimmed;
      })
      .catch((err) => {
        loadingPromises.delete(key);
        throw err;
      });

    loadingPromises.set(key, promise);
    return promise;
  }

  function preloadAmharic() {
    if (preloadStarted) return;
    preloadStarted = true;
    const ctx = getAudioContext();
    if (!ctx) return;
    Promise.allSettled(PRELOAD_KEYS.map((key) => loadAmharicClip(key)));
  }

  function stop() {
    playToken++;

    for (const src of activeSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch (_) {
        // Ignore already-stopped nodes
      }
    }
    activeSources = [];

    if (activeHtmlAudio) {
      try {
        activeHtmlAudio.onended = null;
        activeHtmlAudio.onerror = null;
        activeHtmlAudio.pause();
        activeHtmlAudio.currentTime = 0;
      } catch (_) {
        // Ignore audio element reset errors
      }
      activeHtmlAudio = null;
    }

    if ('speechSynthesis' in global) {
      try {
        global.speechSynthesis.cancel();
      } catch (_) {
        // Ignore speechSynthesis cancel errors
      }
    }

    setSpeakingState(false);
  }

  function speakViaSpeechSynthesis(text, langTag, token) {
    if (!('speechSynthesis' in global)) {
      setSpeakingState(false);
      return false;
    }

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = langTag;
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    const voices = global.speechSynthesis.getVoices() || [];
    const prefix = langTag.split('-')[0].toLowerCase();
    const matched = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(prefix));
    if (matched) {
      utterance.voice = matched;
    }

    utterance.onstart = () => {
      if (token === playToken) setSpeakingState(true);
    };
    utterance.onend = () => {
      if (token === playToken) setSpeakingState(false);
    };
    utterance.onerror = () => {
      if (token === playToken) setSpeakingState(false);
    };

    setSpeakingState(true);
    global.speechSynthesis.speak(utterance);
    return true;
  }

  async function playHtmlAudioSequence(seq, token) {
    for (const item of seq) {
      if (token !== playToken) return;
      if (item === '_pause_') {
        await new Promise((r) => setTimeout(r, 120));
        continue;
      }
      await new Promise((resolve, reject) => {
        if (token !== playToken) {
          resolve();
          return;
        }
        const audio = new Audio(`${audioBasePath}/${item}.mp3`);
        activeHtmlAudio = audio;
        audio.onended = () => {
          if (activeHtmlAudio === audio) activeHtmlAudio = null;
          resolve();
        };
        audio.onerror = () => {
          if (activeHtmlAudio === audio) activeHtmlAudio = null;
          reject(new Error(`HTMLAudio failed for ${item}`));
        };
        audio.play().catch(reject);
      });
    }
    if (token === playToken) {
      setSpeakingState(false);
    }
  }

  async function speakAmharic(val, count, token) {
    const seq = getAmharicSequence(val, count);
    const amText = buildAmharicText(val, count);
    const clipKeys = seq.filter((item) => item !== '_pause_');

    setSpeakingState(true);

    try {
      const ctx = getAudioContext();
      if (!ctx) throw new Error('No AudioContext');
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const buffers = await Promise.all(clipKeys.map((k) => loadAmharicClip(k)));
      if (token !== playToken) return;

      const bufferByKey = new Map();
      clipKeys.forEach((k, idx) => bufferByKey.set(k, buffers[idx]));

      let cursor = ctx.currentTime + 0.02;
      let lastNode = null;

      for (const item of seq) {
        if (item === '_pause_') {
          cursor += 0.13;
          continue;
        }
        const buf = bufferByKey.get(item);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(ctx.destination);
        src.start(cursor);
        activeSources.push(src);
        lastNode = src;
        cursor += buf.duration + 0.014;
      }

      if (lastNode) {
        lastNode.onended = () => {
          if (token === playToken) {
            activeSources = [];
            setSpeakingState(false);
          }
        };
      } else if (token === playToken) {
        setSpeakingState(false);
      }
    } catch (webAudioErr) {
      if (token !== playToken) return;
      try {
        await playHtmlAudioSequence(seq, token);
      } catch (_) {
        if (token === playToken) {
          speakViaSpeechSynthesis(amText, 'am-ET', token);
        }
      }
    }
  }

  function speak(val, count) {
    stop();
    unlockAudio();
    const token = playToken;

    if (currentLang === 'am') {
      speakAmharic(val, count, token);
      return { lang: 'am', text: buildAmharicText(val, count) };
    }

    const enText = buildEnglishText(val, count);
    speakViaSpeechSynthesis(enText, 'en-US', token);
    return { lang: 'en', text: enText };
  }

  function syncLanguageUI() {
    const buttons = document.querySelectorAll('[data-voice-lang]');
    buttons.forEach((btn) => {
      const isSelected = btn.getAttribute('data-voice-lang') === currentLang;
      btn.classList.toggle('active', isSelected);
      btn.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
    });
  }

  function setLanguage(lang) {
    const next = lang === 'am' ? 'am' : 'en';
    if (next === currentLang) {
      syncLanguageUI();
      return currentLang;
    }
    currentLang = next;
    saveLanguage(next);
    stop();
    if (next === 'am') {
      unlockAudio();
      preloadAmharic();
    }
    syncLanguageUI();
    return currentLang;
  }

  function bindUI(options) {
    const opts = options || {};
    if (opts.audioBasePath) {
      audioBasePath = opts.audioBasePath.replace(/\/+$/, '');
    }

    syncLanguageUI();
    if (currentLang === 'am') {
      preloadAmharic();
    }

    const buttons = document.querySelectorAll('[data-voice-lang]');
    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const chosen = btn.getAttribute('data-voice-lang');
        setLanguage(chosen);
        if (typeof opts.onLanguageChange === 'function') {
          opts.onLanguageChange(currentLang);
        }
      });
    });

    // Unlock audio on first pointer interaction anywhere in the page
    const unlockOnce = () => {
      unlockAudio();
      if (currentLang === 'am') preloadAmharic();
    };
    document.addEventListener('pointerdown', unlockOnce, { once: true, passive: true });
  }

  global.BirrVoice = {
    bindUI,
    getLanguage: () => currentLang,
    setLanguage,
    speak,
    stop,
    unlockAudio,
    preloadAmharic,
    onSpeakingChange: (fn) => {
      if (typeof fn === 'function') speakingListeners.push(fn);
    },
    // Exposed for automated verification
    _internals: {
      getAmharicSequence,
      buildAmharicText,
      buildEnglishText,
      numberToAmharicClips,
      numberToAmharicText
    }
  };
})(window);
