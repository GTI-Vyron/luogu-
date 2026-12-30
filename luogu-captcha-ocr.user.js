// ==UserScript==
// @name         洛谷 · 图形验证码自动识别（TF.js 本地推理）
// @namespace    https://www.luogu.com.cn/
// @version      1.0.1
// @description  从 Amazing Luogu 提取出来的验证码识别模块，独立成脚本：监听洛谷页面的图形验证码（提交题目 / 上传代码 / 重试弹窗 / 登录页图形验证码），自动识别并填入输入框。本地 TensorFlow.js 推理，识别不合规（不是 4 位字母数字）会自动刷新验证码重新识别。纯本地运行，不收集任何数据。第一次运行会从 cdn.amlg.top 下载模型并缓存，之后离线可用。1.0.1：修复页面初始已存在验证码（如直接打开登录页）时 MutationObserver 不触发导致完全不识别的问题；模型加载去重；新增 __luoguCaptchaOCR.status() 诊断。
// @author       local（提取自 Amazing Luogu by zhangyimin12345&yangrenrui）
// @match        https://www.luogu.com.cn/*
// @match        https://*.luogu.com.cn/*
// @match        https://www.luogu.com/*
// @match        https://*.luogu.com/*
// @run-at       document-idle
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        unsafeWindow
// @connect      cdn.amlg.top
// @require      https://cdn.amlg.top/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js?version=1.3.3
// ==/UserScript==

(function () {
  'use strict';

  /* ============================================================
   * 开关：想关掉识别，把下面 enabled 改成 false 即可。
   * ============================================================ */
  var CONFIG = {
    enabled: true,
    modelUrl: 'https://cdn.amlg.top/amlg/OCRCaptcha.js',
    cacheKey: 'luoguCaptchaOCRCode',
    alphabet: 'abcdefghijklmnopqrstuvwxyz123456789',
    expectedLength: 4,
    pollIntervalMs: 220
  };

  if (!CONFIG.enabled) {
    console.debug('[洛谷验证码识别] 已在 CONFIG 里关闭，退出。');
    return;
  }
  if (typeof tf === 'undefined') {
    console.error('[洛谷验证码识别] TensorFlow.js 未加载：@require 从 cdn.amlg.top 加载 tf.min.js 失败。请确认网络能访问 cdn.amlg.top，或在 Tampermonkey 设置里允许该域名。');
    try {
      unsafeWindow.__luoguCaptchaOCR = {
        version: '1.0.1',
        error: 'tf-missing: @require tf.min.js 加载失败（cdn.amlg.top）'
      };
    } catch (e) {}
    return;
  }

  // 模型拓扑与权重（从 OCRCaptcha.js 里取出来的全局变量）
  var VERSION = '1.0.1';
  var MODEL_TOPOLOGY = null;
  var WEIGHT_SPECS = null;
  var WEIGHTS_BASE64 = null;
  var model = null;
  var modelPromise = null;

  /* ---------- 下载并缓存模型代码 ---------- */
  function fetchModelCode() {
    // 优先读缓存
    try {
      var cached = GM_getValue(CONFIG.cacheKey, '');
      if (cached) return Promise.resolve(cached);
    } catch (e) {}

    // 没有缓存就跨域下载
    return new Promise(function (resolve, reject) {
      GM_xmlhttpRequest({
        method: 'GET',
        url: CONFIG.modelUrl,
        timeout: 15000,
        onload: function (res) {
          if (res.status < 200 || res.status >= 300) {
            reject(new Error('模型下载 HTTP ' + res.status));
            return;
          }
          var code = res.responseText;
          try { GM_setValue(CONFIG.cacheKey, code); } catch (e) {
            console.warn('[洛谷验证码识别] 模型缓存写入失败（可能超存储上限）', e);
          }
          resolve(code);
        },
        onerror: function () { reject(new Error('模型下载网络错误')); },
        ontimeout: function () { reject(new Error('模型下载超时')); }
      });
    });
  }

  /* ---------- 从模型代码里解出拓扑 / 权重规格 / 权重 base64 ---------- */
  function loadModelFromCode(code) {
    var getter = new Function(code + '; return { MODEL_TOPOLOGY, WEIGHT_SPECS, WEIGHTS_BASE64 };');
    var data = getter();
    MODEL_TOPOLOGY = data.MODEL_TOPOLOGY;
    WEIGHT_SPECS = data.WEIGHT_SPECS;
    WEIGHTS_BASE64 = data.WEIGHTS_BASE64;
  }

  /* ---------- 构建 TF.js 模型（含拓扑字段兼容修正） ---------- */
  function ensureModel() {
    if (model) return Promise.resolve(model);
    if (modelPromise) return modelPromise;

    modelPromise = fetchModelCode().then(function (code) {
      loadModelFromCode(code);

      var topo = JSON.parse(JSON.stringify(MODEL_TOPOLOGY));
      var topoConfig = topo.model_config.config;
      if (topo.model_config.class_name === 'Functional') {
        topo.model_config.class_name = 'Model';
      }
      var layers = topoConfig.layers;
      for (var i = 0; i < layers.length; i++) {
        var l = layers[i];
        if (l.class_name === 'InputLayer' && l.config.batch_shape && !l.config.batchInputShape) {
          l.config.batchInputShape = l.config.batch_shape;
          delete l.config.batch_shape;
        }
        if (Array.isArray(l.inbound_nodes)) {
          l.inbound_nodes = l.inbound_nodes.map(function (n) {
            if (Array.isArray(n)) return n;
            if (n && typeof n === 'object' && Array.isArray(n.args)) {
              return n.args.map(function (a) {
                var kh = a && a.config && a.config.keras_history;
                return Array.isArray(kh) ? [kh[0], kh[1], kh[2], n.kwargs || {}] : null;
              }).filter(Boolean);
            }
            return [];
          });
        }
        if (l.config && l.config.dtype && typeof l.config.dtype === 'object') {
          var dn = l.config.dtype.config && l.config.dtype.config.name;
          l.config.dtype = dn === 'mixed_float16' ? 'float32' : (dn || 'float32');
        }
      }
      if (topoConfig.input_layers && topoConfig.input_layers.length > 0 &&
          !Array.isArray(topoConfig.input_layers[0])) {
        topoConfig.input_layers = [topoConfig.input_layers];
      }
      if (topoConfig.output_layers && topoConfig.output_layers.length > 0 &&
          !Array.isArray(topoConfig.output_layers[0])) {
        topoConfig.output_layers = [topoConfig.output_layers];
      }

      var binary = atob(WEIGHTS_BASE64);
      var buf = new ArrayBuffer(binary.length);
      var view = new Uint8Array(buf);
      for (var j = 0; j < binary.length; j++) view[j] = binary.charCodeAt(j);

      return tf.loadLayersModel(tf.io.fromMemory({
        modelTopology: topo,
        weightSpecs: WEIGHT_SPECS,
        weightData: buf
      }));
    }).then(function (m) {
      model = m;
      modelPromise = null;
      console.debug('[洛谷验证码识别] 模型加载完成。');
      return model;
    }).catch(function (e) {
      modelPromise = null;
      throw e;
    });
    return modelPromise;
  }

  /* ---------- 洛谷页面上 4 种验证码位置 ---------- */
  var CAPTCHA_CONFIGS = [
    { img: "div[class='img']>img[src*='/lg4/captcha?_t=']",
      input: "input.lform-size-middle[placeholder*='图形验证码']" },
    { img: '#--swal-problem-submit-captcha',
      input: ".swal2-input[placeholder*='输入上面的验证码']" },
    { img: '#--swal-upload-captcha',
      input: ".swal2-input[placeholder*='输入上面的验证码']" },
    { img: '#--swal-retry-captcha',
      input: ".swal2-input[placeholder*='输入上面的验证码']" }
  ];

  var lastSig = '';
  var isWatching = false;

  function findCaptcha() {
    for (var i = 0; i < CAPTCHA_CONFIGS.length; i++) {
      var cfg = CAPTCHA_CONFIGS[i];
      var img = document.querySelector(cfg.img);
      var input = document.querySelector(cfg.input);
      if (img && input) return { img: img, input: input };
    }
    return null;
  }

  /* ---------- 用 canvas 取一张截图做签名：只有真换了一张图才重识别 ---------- */
  function imageSignature(img) {
    var c = document.createElement('canvas');
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    var ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    return c.toDataURL('image/jpeg').split(',')[1];
  }

  /* ---------- 识别并填入 ---------- */
  function recognizeAndFill(img, input) {
    ensureModel().then(function (m) {
      return tf.tidy(function () {
        var canvas = document.createElement('canvas');
        canvas.width = 90;
        canvas.height = 35;
        var ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, 90, 35);
        var inputTensor = tf.browser.fromPixels(canvas).div(255).expandDims(0);
        var logits = m.predict(inputTensor);
        var chars = [];
        for (var i = 0; i < CONFIG.expectedLength; i++) {
          var idx = logits.slice([0, i, 0], [1, 1, CONFIG.alphabet.length]).argMax(-1).dataSync()[0];
          chars.push(CONFIG.alphabet[idx]);
        }
        return chars.join('');
      });
    }).then(function (code) {
      code = (code || '').trim();
      if (!code || !/^[0-9a-zA-Z]{4}$/.test(code)) {
        console.debug('[洛谷验证码识别] 不合规，自动刷新 | 结果：', code);
        input.value = '';
        lastSig = '';
        try { img.click(); } catch (e) {}
        return;
      }
      input.value = code;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
      console.debug('[洛谷验证码识别] 识别填充成功：', code);
    }).catch(function (e) {
      console.error('[洛谷验证码识别] 识别失败', e);
    });
  }

  /* ---------- 轮询：发现验证码图、等它加载完、签名变化就识别 ---------- */
  function startWatch() {
    var found = findCaptcha();
    if (!found) {
      setTimeout(startWatch, CONFIG.pollIntervalMs);
      return;
    }
    var img = found.img;
    var input = found.input;

    if (img.naturalWidth <= 0 || img.naturalHeight <= 0) {
      setTimeout(startWatch, 100);
      return;
    }
    var sig = imageSignature(img);
    if (sig !== lastSig) {
      lastSig = sig;
      recognizeAndFill(img, input);
    }
    setTimeout(startWatch, CONFIG.pollIntervalMs);
  }

  /* ---------- 页面出现验证码时启动轮询（MutationObserver 只触发一次） ---------- */
  function boot() {
    console.info('[洛谷验证码识别] v' + VERSION + ' 已启动，模型预加载中…');

    // 预加载模型，等真出现验证码时直接用
    ensureModel().then(function () {
      console.debug('[洛谷验证码识别] 模型就绪。');
    }).catch(function (e) {
      console.error('[洛谷验证码识别] 模型预加载失败', e);
    });

    // 关键修复：@run-at document-idle 时页面已渲染完，登录页等位置的验证码
    // 可能在脚本运行前就已在 DOM 中，MutationObserver 只对「之后」的变化生效，
    // 不先手动查一次的话，初始已存在的验证码永远不会被识别。
    if (findCaptcha()) {
      isWatching = true;
      console.debug('[洛谷验证码识别] 页面已存在验证码，开始监听。');
      startWatch();
      return;
    }

    if (!document.body) {
      setTimeout(boot, 60);
      return;
    }
    var observer = new MutationObserver(function () {
      if (isWatching) return;
      if (findCaptcha()) {
        isWatching = true;
        observer.disconnect();
        console.debug('[洛谷验证码识别] 检测到验证码，开始监听。');
        startWatch();
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  /* ---------- F12 诊断入口：__luoguCaptchaOCR.status() ---------- */
  try {
    var diag = {
      version: VERSION,
      status: function () {
        return {
          version: VERSION,
          tfLoaded: typeof tf !== 'undefined',
          modelLoaded: !!model,
          watching: isWatching,
          captchaFound: !!findCaptcha(),
          lastSigLength: lastSig ? lastSig.length : 0
        };
      },
      recognizeNow: function () {
        var f = findCaptcha();
        if (!f) return '页面上没找到验证码 img/input';
        lastSig = '';
        recognizeAndFill(f.img, f.input);
        return '已触发一次识别';
      }
    };
    try { unsafeWindow.__luoguCaptchaOCR = diag; } catch (e) {}
    window.__luoguCaptchaOCR = diag;
  } catch (e) {}

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true });
  } else {
    boot();
  }
})();
