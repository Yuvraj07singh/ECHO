/**
 * Echo — quick phrases for the signer.
 *
 * One tap says a common line out loud in the hearing person's language, so a
 * conversation never stalls when a sign isn't read. The translations are built
 * in: they work offline, instantly, and without a translation service.
 * The signer can also type anything for Echo to say.
 */
(() => {
  'use strict';

  // Keys match the hearing language's base code (en, hi, es, ...).
  const PHRASES = [
    {
      id: 'deaf', label: 'I’m deaf',
      en: 'I am deaf. Echo speaks for me.',
      hi: 'मैं बधिर हूँ। Echo मेरी ओर से बोलता है।',
      es: 'Soy una persona sorda. Echo habla por mí.',
      fr: 'Je suis une personne sourde. Echo parle pour moi.',
      de: 'Ich bin gehörlos. Echo spricht für mich.',
      ar: 'أنا من الصم. Echo يتحدث نيابةً عني.',
      ja: '私は耳が聞こえません。Echoが私の代わりに話します。',
      zh: '我是聋人。Echo 替我说话。',
      ko: '저는 청각장애인입니다. Echo가 저 대신 말해요.',
      pt: 'Sou uma pessoa surda. O Echo fala por mim.',
      ru: 'Я не слышу. Echo говорит за меня.',
      it: 'Sono una persona sorda. Echo parla per me.',
    },
    {
      id: 'slow', label: 'Speak slowly',
      en: 'Please speak slowly and clearly.',
      hi: 'कृपया धीरे और साफ़ बोलिए।',
      es: 'Por favor, hable despacio y con claridad.',
      fr: 'Parlez lentement et clairement, s’il vous plaît.',
      de: 'Bitte sprechen Sie langsam und deutlich.',
      ar: 'من فضلك تحدث ببطء وبوضوح.',
      ja: 'ゆっくり、はっきり話してください。',
      zh: '请说慢一点，说清楚一些。',
      ko: '천천히 또박또박 말씀해 주세요.',
      pt: 'Por favor, fale devagar e com clareza.',
      ru: 'Пожалуйста, говорите медленно и чётко.',
      it: 'Per favore, parli lentamente e chiaramente.',
    },
    {
      id: 'repeat', label: 'Say again',
      en: 'Sorry, could you say that again?',
      hi: 'माफ़ कीजिए, क्या आप फिर से कह सकते हैं?',
      es: 'Perdón, ¿puede repetirlo?',
      fr: 'Pardon, pouvez-vous répéter ?',
      de: 'Entschuldigung, können Sie das wiederholen?',
      ar: 'عذرًا، هل يمكنك أن تعيد ذلك؟',
      ja: 'すみません、もう一度言ってもらえますか？',
      zh: '不好意思，可以再说一遍吗？',
      ko: '죄송하지만, 다시 한번 말씀해 주시겠어요?',
      pt: 'Desculpe, pode repetir?',
      ru: 'Извините, можете повторить?',
      it: 'Scusi, può ripetere?',
    },
    {
      id: 'write', label: 'Write it down',
      en: 'Could you write it down, please?',
      hi: 'क्या आप इसे लिखकर बता सकते हैं?',
      es: '¿Puede escribirlo, por favor?',
      fr: 'Pouvez-vous l’écrire, s’il vous plaît ?',
      de: 'Können Sie das bitte aufschreiben?',
      ar: 'هل يمكنك كتابة ذلك من فضلك؟',
      ja: '書いてもらえますか？',
      zh: '可以请您写下来吗？',
      ko: '글로 써 주실 수 있나요?',
      pt: 'Pode escrever, por favor?',
      ru: 'Не могли бы вы написать это?',
      it: 'Può scriverlo, per favore?',
    },
    {
      id: 'wait', label: 'One moment',
      en: 'One moment, please.',
      hi: 'कृपया एक पल रुकिए।',
      es: 'Un momento, por favor.',
      fr: 'Un instant, s’il vous plaît.',
      de: 'Einen Moment, bitte.',
      ar: 'لحظة من فضلك.',
      ja: '少々お待ちください。',
      zh: '请稍等。',
      ko: '잠시만 기다려 주세요.',
      pt: 'Um momento, por favor.',
      ru: 'Одну минуту, пожалуйста.',
      it: 'Un momento, per favore.',
    },
    {
      id: 'yes', label: 'Yes',
      en: 'Yes.', hi: 'हाँ।', es: 'Sí.', fr: 'Oui.', de: 'Ja.', ar: 'نعم.',
      ja: 'はい。', zh: '是的。', ko: '네.', pt: 'Sim.', ru: 'Да.', it: 'Sì.',
    },
    {
      id: 'no', label: 'No',
      en: 'No.', hi: 'नहीं।', es: 'No.', fr: 'Non.', de: 'Nein.', ar: 'لا.',
      ja: 'いいえ。', zh: '不是。', ko: '아니요.', pt: 'Não.', ru: 'Нет.', it: 'No.',
    },
    {
      id: 'thanks', label: 'Thank you',
      en: 'Thank you.', hi: 'धन्यवाद।', es: 'Gracias.', fr: 'Merci.', de: 'Danke.', ar: 'شكرًا.',
      ja: 'ありがとうございます。', zh: '谢谢。', ko: '감사합니다.', pt: 'Agradeço muito.', ru: 'Спасибо.', it: 'Grazie.',
    },
    {
      id: 'help', label: 'I need help',
      en: 'I need help.',
      hi: 'मुझे मदद चाहिए।',
      es: 'Necesito ayuda.',
      fr: 'J’ai besoin d’aide.',
      de: 'Ich brauche Hilfe.',
      ar: 'أحتاج إلى مساعدة.',
      ja: '助けが必要です。',
      zh: '我需要帮助。',
      ko: '도움이 필요해요.',
      pt: 'Preciso de ajuda.',
      ru: 'Мне нужна помощь.',
      it: 'Ho bisogno di aiuto.',
    },
  ];

  /**
   * Fill `container` with phrase chips and a "type to say" box.
   *   opts.lang()              the hearing language's base code, e.g. 'hi'
   *   opts.onSay(text, spoken, how) text in English (or as typed), what to say aloud,
   *                            and 'Tapped' or 'Typed'
   */
  function mount(container, opts) {
    const make = (tag, cls, text) => {
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text) node.textContent = text;
      return node;
    };
    container.replaceChildren();
    const chips = make('div', 'phrase-chips');
    for (const p of PHRASES) {
      const b = make('button', 'fix-chip phrase-chip', p.label);
      b.type = 'button';
      b.title = p.en;
      b.addEventListener('click', () => {
        const code = opts.lang();
        opts.onSay(p.en, p[code] || p.en, 'Tapped');
      });
      chips.append(b);
    }

    const form = make('form', 'phrase-type');
    form.autocomplete = 'off';
    const input = make('input', 'field');
    input.type = 'text';
    input.maxLength = 200;
    input.placeholder = 'Type anything for Echo to say';
    input.setAttribute('aria-label', 'Type something for Echo to say out loud');
    const say = make('button', 'btn btn-signal btn-sm', 'Say it');
    say.type = 'submit';
    form.append(input, say);
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text) return;
      opts.onSay(text, text, 'Typed');
      input.value = '';
    });

    container.append(chips, form);
  }

  window.EchoPhrases = { mount, PHRASES };
})();
