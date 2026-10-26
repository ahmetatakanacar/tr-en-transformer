(function () {
  'use strict';

  const MAX_CHARS = 2000;
  const WARN_RATIO = 0.9;           
  const REQUEST_TIMEOUT_MS = 90000; 
  const COPIED_FEEDBACK_MS = 1800;

  const MODE = 'quality';

  const MESSAGES = {
    empty: 'Çevirmek için önce bir metin yazmalısın.',
    tooLong: `Metin çok uzun. En fazla ${MAX_CHARS.toLocaleString('tr-TR')} karakter çevirebilirim.`,
    invalid: 'Gönderilen metin geçerli değil. Metni kontrol edip tekrar dene.',
    network: 'Sunucuya ulaşılamıyor. Bağlantını kontrol edip tekrar dene.',
    timeout: 'Sunucu zamanında yanıt vermedi. Daha kısa bir metinle tekrar dene.',
    server: 'Sunucuda bir sorun oluştu. Biraz sonra tekrar dene.',
    unknown: 'Çeviri yapılamadı. Biraz sonra tekrar dene.',
  };

  const EXAMPLES = [
    {
      tag: 'haber başlığı',
      text: 'Elton John ve Rusya Devlet Başkanı Vladimir Putin eşcinsel haklarını görüşmek üzere bir araya gelecek',
    },
    {
      tag: 'haber',
      text: 'Juncker, "Bu para Türkiye için değil Türkiye\'deki Suriyeli mülteciler için."',
    },
    {
      tag: 'günlük konuşma',
      text: 'Seni uyandırmak zorundaydık.',
    },
    {
      tag: 'günlük konuşma',
      text: 'Tamam, yarın konuşuruz.',
    },
    {
      tag: 'uzun, yan cümleli',
      text: 'Avrupa\'nın tüm mültecilere ev sahipliği yapamayacağını söyleyen Dalai Lama, mevcut mülteci krizine gerçek çözümün Orta Doğu\'da yattığını ekledi.',
    },
    {
      tag: 'iki cümle',
      text: 'Federal Kriminal Dairesi, İstanbul saldırısının ardından dört uzmanı İstanbul\'a göndermişti. Münch, saldırının hedefinin Alman vatandaşları değil, Türkiye olduğunu söyledi.',
    },
  ];

  const $ = (id) => document.getElementById(id);

  const el = {
    form: $('form'),
    stage: $('stage'),
    source: $('source'),
    counter: $('counter'),
    limitHint: $('limit-hint'),
    output: $('output'),
    meta: $('meta'),
    copy: $('copy'),
    copyStatus: $('copy-status'),
    translate: $('translate'),
    error: $('error'),
    examples: $('examples'),
    shortcut: $('shortcut'),
    status: $('status'),
    statusText: $('status-text'),
    statusRetry: $('status-retry'),
  };

  let inFlight = false;
  let copyTimer = null;

  function countChars(text) {
    return Array.from(text).length;
  }

  function isOverLimit() {
    return countChars(el.source.value) > MAX_CHARS;
  }

  function updateCounter() {
    const count = countChars(el.source.value);
    let level = 'ok';
    let hint = '';

    if (count > MAX_CHARS) {
      level = 'over';
      hint = `${(count - MAX_CHARS).toLocaleString('tr-TR')} karakter fazla`;
    } else if (count >= MAX_CHARS * WARN_RATIO) {
      level = 'near';
      hint = 'Sınıra yaklaşıyorsun';
    }

    el.counter.textContent = `${count.toLocaleString('tr-TR')} / ${MAX_CHARS.toLocaleString('tr-TR')}`;
    el.counter.dataset.level = level;
    if (el.limitHint.textContent !== hint) el.limitHint.textContent = hint;

    refreshTranslateButton();
  }

  function refreshTranslateButton() {
    el.translate.disabled = inFlight || isOverLimit();
  }

  function setStageState(state) {
    el.stage.dataset.state = state;
  }

  function setBusy(busy) {
    inFlight = busy;
    el.output.setAttribute('aria-busy', String(busy));
    el.translate.textContent = busy ? 'Çevriliyor…' : 'Çevir';
    el.copy.disabled = busy || !el.output.querySelector('.result');
    el.examples.querySelectorAll('button').forEach((b) => { b.disabled = busy; });
    refreshTranslateButton();
  }

  function renderOutput(className, text) {
    const p = document.createElement('p');
    p.className = className;
    p.textContent = text;
    el.output.replaceChildren(p);
    return p;
  }

  function showLoading() {
    clearError();
    el.meta.textContent = '';
    setStageState('loading');
    renderOutput('placeholder is-loading', 'Çevriliyor…').lang = 'tr';
  }

  function showResult(data) {
    const p = renderOutput('result is-fresh', data.translation);
    p.lang = 'en';
    el.meta.textContent = `${Math.round(data.time_ms)} ms`;
    setStageState('done');
  }

  function showError(message) {
    el.error.textContent = message;
    el.error.hidden = false;
    setStageState('idle');
  }

  function clearError() {
    el.error.hidden = true;
    el.error.textContent = '';
  }

  function resetOutput() {
    renderOutput('placeholder', 'Çeviri burada görünecek.').lang = 'tr';
    el.meta.textContent = '';
  }

  class ApiError extends Error {
    constructor(status, body) {
      super(`HTTP ${status}`);
      this.status = status;
      this.body = body;
    }
  }

  async function requestJson(url, options) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new ApiError(response.status, body);
      return body;
    } finally {
      clearTimeout(timer);
    }
  }

  function requestTranslation(text) {
    return requestJson('/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode: MODE }),
    });
  }

  function messageForValidation(detail) {
    const kinds = Array.isArray(detail)
      ? detail.map((item) => String((item && item.type) || ''))
      : [];
    if (kinds.some((t) => /too_long|max_length/.test(t))) return MESSAGES.tooLong;
    if (kinds.some((t) => /too_short|min_length|missing/.test(t))) return MESSAGES.empty;
    return MESSAGES.invalid;
  }

  function messageForError(error) {
    if (error instanceof ApiError) {
      const detail = error.body && error.body.detail;
      if (error.status === 400) return MESSAGES.empty;
      if (error.status === 422) return messageForValidation(detail);
      if (error.status >= 500) return MESSAGES.server;
      return MESSAGES.unknown;
    }
    if (error && error.name === 'AbortError') return MESSAGES.timeout;
    if (error instanceof TypeError) return MESSAGES.network;
    return MESSAGES.unknown;
  }

  async function submit() {
    if (inFlight) return;

    const text = el.source.value;
    if (!text.trim()) {
      showError(MESSAGES.empty);
      el.source.focus();
      return;
    }
    if (isOverLimit()) {
      showError(MESSAGES.tooLong);
      return;
    }

    const buttonHadFocus = document.activeElement === el.translate;
    setBusy(true);
    showLoading();

    try {
      const data = await requestTranslation(text);
      showResult(data);
    } catch (error) {
      resetOutput();
      showError(messageForError(error));

      if (!(error instanceof ApiError)) checkHealth();
    } finally {
      setBusy(false);
      if (buttonHadFocus) el.translate.focus();
    }
  }

  async function writeToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const scratch = document.createElement('textarea');
    scratch.value = text;
    scratch.setAttribute('readonly', '');
    scratch.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
    document.body.appendChild(scratch);
    scratch.select();
    const ok = document.execCommand('copy');
    scratch.remove();
    if (!ok) throw new Error('copy failed');
  }

  function flashCopyLabel(label, announcement) {
    clearTimeout(copyTimer);
    el.copy.textContent = label;
    el.copyStatus.textContent = announcement;
    copyTimer = setTimeout(() => {
      el.copy.textContent = 'Kopyala';
      el.copyStatus.textContent = '';
    }, COPIED_FEEDBACK_MS);
  }

  async function copyTranslation() {
    const result = el.output.querySelector('.result');
    if (!result) return;
    try {
      await writeToClipboard(result.textContent);
      flashCopyLabel('Kopyalandı', 'Çeviri panoya kopyalandı.');
    } catch (error) {
      flashCopyLabel('Kopyalanamadı', 'Çeviri panoya kopyalanamadı.');
    }
  }

  function setStatus(state, text) {
    el.status.dataset.state = state;
    el.statusText.textContent = text;
    el.statusRetry.hidden = state !== 'down';
  }

  async function checkHealth() {
    setStatus('checking', 'Servis kontrol ediliyor…');
    try {
      const data = await requestJson('/health');
      if (data && data.status === 'ok') {
        const device = data.device === 'cuda' ? 'GPU' : 'CPU';
        setStatus('ok', `Servis çalışıyor · ${device}`);
        if (data.model) el.status.title = `Model: ${data.model}`;
      } else {
        setStatus('down', 'Servis beklenmedik bir yanıt verdi');
      }
    } catch (error) {
      setStatus('down', 'Servise ulaşılamıyor');
    }
  }

  function renderExamples() {
    const items = EXAMPLES.map((example) => {
      const item = document.createElement('li');
      const button = document.createElement('button');
      const tag = document.createElement('span');
      const text = document.createElement('span');

      button.type = 'button';
      button.className = 'example';
      tag.className = 'example-tag';
      tag.textContent = example.tag;
      text.className = 'example-text';
      text.textContent = example.text;
      text.lang = 'tr';

      button.append(tag, text);
      button.addEventListener('click', () => useExample(example.text));
      item.appendChild(button);
      return item;
    });
    el.examples.replaceChildren(...items);
  }

  function useExample(text) {
    if (inFlight) return;
    el.source.value = text;
    updateCounter();
    submit();
  }

  function onKeydown(event) {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      submit();
    }
  }

  function bindEvents() {
    el.form.addEventListener('submit', (event) => {
      event.preventDefault();
      submit();
    });
    el.source.addEventListener('input', () => {
      updateCounter();
      if (!el.error.hidden) clearError();
    });
    el.source.addEventListener('keydown', onKeydown);
    el.copy.addEventListener('click', copyTranslation);
    el.statusRetry.addEventListener('click', checkHealth);
  }

  function init() {
    if (/Mac|iPhone|iPad/.test(navigator.platform)) {
      el.shortcut.innerHTML = '<kbd>⌘</kbd> <kbd>Enter</kbd>';
    }
    renderExamples();
    bindEvents();
    updateCounter();
    checkHealth();
  }

  init();
})();
