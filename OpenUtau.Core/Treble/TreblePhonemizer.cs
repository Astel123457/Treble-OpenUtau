using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using OpenUtau.Api;
using OpenUtau.Core.G2p;
using OpenUtau.Core.Ustx;
using Serilog;
using Engine = global::Nlsf;

namespace OpenUtau.Core.Treble {
    /// <summary>
    /// Treble's own phonemizers: the phonemes are the engine's X-SAMPA phones. A note's lyric is
    /// read in the phonemizer's language first; a phonetic hint ("word[k a_\"]") gives the
    /// X-SAMPA phones directly, and a lyric that isn't a word of the language is tried as
    /// X-SAMPA. A phone Treble can't sing comes back as an error phoneme (shown red) with a
    /// default length. Timing follows the ENUNU bridge's: onset consonants before the note, the
    /// vowel on it, codas at their own length.
    /// </summary>
    public abstract class TreblePhonemizer : Phonemizer {
        protected USinger? singer;

        public override void SetSinger(USinger singer) {
            this.singer = singer;
        }

        /// <summary>X-SAMPA phones of a lyric in this language, or null if it isn't one.</summary>
        protected abstract List<string>? FromLyric(string lyric, Note? prev);

        static string[] Split(string? s) => (s ?? string.Empty).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

        /// <summary>The phones of a note: hint, else lyric, else the lyric as X-SAMPA; null if none.</summary>
        List<string>? Symbols(Note note, Note? prev) {
            if (!string.IsNullOrWhiteSpace(note.phoneticHint)) {
                return Split(note.phoneticHint).ToList();
            }
            var lyric = note.lyric?.Trim() ?? string.Empty;
            var x = FromLyric(lyric, prev);
            if (x != null) {
                return x;
            }
            var toks = Split(lyric);
            return toks.Length > 0 && toks.All(t => Engine.Lexicon.IsValid(t, out _)) ? toks.ToList() : null;
        }

        public override Result Process(Note[] notes, Note? prev, Note? next, Note? prevNeighbour, Note? nextNeighbour, Note[] prevs) {
            var note = notes[0];
            var lyric = note.lyric?.Trim() ?? string.Empty;
            if (string.IsNullOrWhiteSpace(note.phoneticHint) && Engine.Lexicon.IsRest(lyric)) {
                return MakeSimpleResult("_");   // X-SAMPA silence ("R" would be a phone there)
            }
            var syms = Symbols(note, prevNeighbour);
            if (syms == null || syms.Count == 0) {
                return new Result {
                    phonemes = new[] { new Phoneme {
                        phoneme = lyric,
                        position = 0,
                        error = new Exception($"Treble: \"{lyric}\" is not a {Language} lyric nor X-SAMPA phones"),
                    } },
                };
            }
            // ん takes the place of the next sound (or is uvular before a rest)
            for (int i = 0; i < syms.Count; i++) {
                if (syms[i] != Engine.Lexicon.Moraic) {
                    continue;
                }
                string? after = i + 1 < syms.Count ? syms[i + 1] : null;
                if (after == null && nextNeighbour is Note nn) {
                    after = Symbols(nn, note)?.FirstOrDefault();
                }
                syms[i] = Engine.Lexicon.PlaceMoraic(after);
            }
            var errors = syms.Select(s => Engine.Lexicon.IsValid(s, out var e) ? null : e).ToList();
            // "+~"/"+*" notes sustain the syllable being sung instead of carrying the
            // next one (the same rule the ENUNU/Arpasing phonemizers apply), so they
            // give no anchor to the phone layout: their time just extends the vowels.
            // A plain "+" does anchor the next syllable, as before.
            var anchors = notes.Where(n => !IsVowelExtension(n)).ToList();
            if (anchors.Count == 0) anchors = notes.ToList();
            var starts = anchors.Select(n => TickToMs(n.position) / 1000.0).ToList();
            var last = notes[^1];
            double end = TickToMs(last.position + last.duration) / 1000.0;
            double? prevStart = prevNeighbour is Note pn ? TickToMs(pn.position) / 1000.0
                : prev is Note p ? TickToMs(p.position + p.duration) / 1000.0 : null;
            var placed = Engine.Lexicon.Place(syms, starts, end, prevStart, errors, CodaEnd(notes, nextNeighbour));
            return new Result {
                phonemes = placed.Select((ph, i) => new Phoneme {
                    phoneme = ph.Sym,
                    position = MsToTick(ph.Start * 1000.0) - note.position,
                    index = i,
                    error = ph.Error == null ? null : new Exception($"Treble: {ph.Error}"),
                }).ToArray(),
            };
        }

        static bool IsVowelExtension(Note n) {
            var l = n.lyric?.Trim() ?? string.Empty;
            return l.StartsWith("+~") || l.StartsWith("+*");
        }

        /// <summary>Where this group's phones must end: the next note's onset consonants sit
        /// before that note (<see cref="Engine.Lexicon.OnsetStart"/>), and OpenUtau gives every
        /// phoneme the span up to the next phoneme — an overlap would crush this group's coda
        /// phones. Null when the next note isn't adjacent: its onset then stays inside the rest.</summary>
        double? CodaEnd(Note[] notes, Note? nextNeighbour) {
            if (nextNeighbour is not Note nn) return null;
            var symsNext = Symbols(nn, notes[^1]);
            double sNext = TickToMs(nn.position) / 1000.0;
            double prevStartNext = TickToMs(notes[0].position) / 1000.0;
            return Engine.Lexicon.OnsetStart(symsNext ?? new List<string>(), sNext, prevStartNext);
        }

        string Language => GetType().GetCustomAttributes(typeof(PhonemizerAttribute), false)
            .OfType<PhonemizerAttribute>().FirstOrDefault()?.Language ?? "lyric";
    }

    [Phonemizer("Treble Japanese Phonemizer", "TREBLE JA", language: "JA")]
    public class TrebleJapanesePhonemizer : TreblePhonemizer {
        /// <summary>prev: the note right before, when it is adjacent.</summary>
        protected override List<string>? FromLyric(string lyric, Note? prev) {
            var before = prev is Note p ? Engine.Lexicon.Japanese(p.lyric) : null;
            if (lyric is "ー" or "-") {
                // a long vowel: the previous note's vowel again
                var v = before?.LastOrDefault(Engine.Lexicon.IsVowel);
                return v == null ? null : new List<string> { v };
            }
            var syms = Engine.Lexicon.Japanese(lyric);
            // ざ.. じ.. ず/づ: affricates [dz] [dʑ] at a phrase start and after ん / っ, fricatives
            // [z] [ʑ] between vowels (standard Japanese allophony)
            if (syms is { Count: > 0 } && before is { Count: > 0 } && Engine.Lexicon.IsVowel(before[^1])) {
                if (syms[0] == "dz") syms[0] = "z";
                else if (syms[0] == "dz\\") syms[0] = "z\\";
            }
            return syms;
        }
    }

    /// <summary>
    /// A language through one of OpenUtau's G2Ps (the same ones the DiffSinger phonemizers use),
    /// mapped to X-SAMPA by the engine's table for that language. A singer's own dictionary
    /// (DictionaryName in the bank folder, or the plugin folder) is asked first.
    /// </summary>
    public abstract class TrebleG2pPhonemizer : TreblePhonemizer {
        IG2p? g2p;
        protected abstract string LangCode { get; }
        protected abstract IG2p BaseG2p();
        /// <summary>A user dictionary file in G2pDictionary format, if the language has one.</summary>
        protected virtual string? DictionaryName => null;
        /// <summary>Prefix of this G2P's symbols in the language table (German Marzipan: "mz_").</summary>
        protected virtual string SymbolPrefix => string.Empty;

        public override void SetSinger(USinger singer) {
            base.SetSinger(singer);
            g2p = LoadG2p();
        }

        IG2p LoadG2p() {
            var g2ps = new List<IG2p>();
            if (DictionaryName != null) {
                foreach (var path in new[] {
                    singer != null && singer.Found ? Path.Combine(singer.Location, DictionaryName) : null,
                    Path.Combine(PluginDir, DictionaryName) }) {
                    if (path != null && File.Exists(path)) {
                        try {
                            g2ps.Add(G2pDictionary.NewBuilder().Load(File.ReadAllText(path)).Build());
                        } catch (Exception e) {
                            Log.Error(e, $"Failed to load {path}");
                        }
                    }
                }
            }
            g2ps.Add(BaseG2p());
            return new G2pFallbacks(g2ps.ToArray());
        }

        protected virtual List<string>? Map(string[] symbols) => Engine.Lexicon.FromG2p(LangCode, symbols, SymbolPrefix);

        protected override List<string>? FromLyric(string lyric, Note? prev) {
            g2p ??= LoadG2p();
            string[]? symbols;
            try {
                symbols = g2p.Query(lyric.ToLowerInvariant());
            } catch (Exception e) {
                Log.Warning(e, $"Treble {LangCode}: G2P failed on \"{lyric}\"");
                return null;
            }
            return symbols == null || symbols.Length == 0 ? null : Map(symbols);
        }
    }

    [Phonemizer("Treble English Phonemizer", "TREBLE EN", language: "EN")]
    public class TrebleEnglishPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "en";
        protected override string DictionaryName => "arpasing.yaml";
        protected override IG2p BaseG2p() => new ArpabetG2p();
        // ARPAbet through the bridge's own map, with its English allophones (ɪ before ŋ, æ before nasals)
        protected override List<string>? Map(string[] symbols) => Engine.Lexicon.EnglishFromArpabet(symbols);
    }

    [Phonemizer("Treble English+ Phonemizer", "TREBLE EN+", language: "EN")]
    public class TrebleEnglishPlusPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "en";
        protected override string DictionaryName => "arpasing.yaml";
        protected override IG2p BaseG2p() => new ArpabetPlusG2p();
    }

    [Phonemizer("Treble German Phonemizer", "TREBLE DE", language: "DE")]
    public class TrebleGermanPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "de";
        protected override IG2p BaseG2p() => new GermanG2p();
    }

    [Phonemizer("Treble German Marzipan Phonemizer", "TREBLE DE MARZ", language: "DE")]
    public class TrebleGermanMarzipanPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "de";
        protected override string SymbolPrefix => "mz_";
        protected override IG2p BaseG2p() => new GermanMarzipanG2p();
    }

    [Phonemizer("Treble French Millefeuille Phonemizer", "TREBLE FR MILLE", language: "FR")]
    public class TrebleFrenchMillefeuillePhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "fr";
        protected override IG2p BaseG2p() => new FrenchMillefeuilleG2p();
    }

    [Phonemizer("Treble Italian Phonemizer", "TREBLE IT", language: "IT")]
    public class TrebleItalianPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "it";
        protected override IG2p BaseG2p() => new ItalianG2p();
    }

    [Phonemizer("Treble Spanish Phonemizer", "TREBLE ES", language: "ES")]
    public class TrebleSpanishPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "es";
        protected override IG2p BaseG2p() => new SpanishG2p();
    }

    [Phonemizer("Treble Portuguese Phonemizer", "TREBLE PT", language: "PT")]
    public class TreblePortuguesePhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "pt";
        protected override IG2p BaseG2p() => new PortugueseG2p();
    }

    [Phonemizer("Treble Russian Phonemizer", "TREBLE RU", language: "RU")]
    public class TrebleRussianPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "ru";
        protected override IG2p BaseG2p() => new RussianG2p();
    }

    [Phonemizer("Treble Ukrainian Phonemizer", "TREBLE UK", language: "UK")]
    public class TrebleUkrainianPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "uk";
        protected override IG2p BaseG2p() => new UkrainianG2p();
    }

    [Phonemizer("Treble Finnish Phonemizer", "TREBLE FI", language: "FI")]
    public class TrebleFinnishPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "fi";
        protected override IG2p BaseG2p() => new DiffSingerFinnishPhonemizerG2p();
    }

    [Phonemizer("Treble Filipino Phonemizer", "TREBLE FIL", language: "FIL")]
    public class TrebleFilipinoPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "fil";
        protected override IG2p BaseG2p() => new FilipinoG2p();
    }

    [Phonemizer("Treble Rule-based Filipino Phonemizer", "TREBLE FIL RULE", language: "FIL")]
    public class TrebleRuleBasedFilipinoPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "fil";
        protected override IG2p BaseG2p() => new RuleBasedFilipinoG2p();
    }

    [Phonemizer("Treble Korean G2P Phonemizer", "TREBLE KO G2P", language: "KO")]
    public class TrebleKoreanG2pPhonemizer : TrebleG2pPhonemizer {
        protected override string LangCode => "ko";
        protected override IG2p BaseG2p() => new KoreanG2p();
    }

    [Phonemizer("Treble Chinese Phonemizer", "TREBLE ZH", language: "ZH")]
    public class TrebleChinesePhonemizer : TreblePhonemizer {
        public override void SetUp(Note[][] groups, UProject project, UTrack track) {
            base.SetUp(groups, project, track);
            BaseChinesePhonemizer.RomanizeNotes(groups);   // hanzi to pinyin, as the other ZH phonemizers
        }

        protected override List<string>? FromLyric(string lyric, Note? prev) => Engine.Lexicon.Mandarin(lyric);
    }

    [Phonemizer("Treble Cantonese Phonemizer", "TREBLE ZH-YUE", language: "ZH-YUE")]
    public class TrebleCantonesePhonemizer : TreblePhonemizer {
        public override void SetUp(Note[][] groups, UProject project, UTrack track) {
            base.SetUp(groups, project, track);
            // hanzi to Jyutping, as the DiffSinger Jyutping phonemizer
            var romanized = Pinyin.Jyutping.Instance.HanziToPinyin(groups.Select(g => g[0].lyric).ToList(),
                Pinyin.CanTone.Style.NORMAL, Pinyin.Error.Default).Select(r => r.pinyin).ToArray();
            for (int i = 0; i < groups.Length && i < romanized.Length; i++) {
                groups[i][0].lyric = romanized[i];
            }
        }

        protected override List<string>? FromLyric(string lyric, Note? prev) => Engine.Lexicon.Cantonese(lyric);
    }

    [Phonemizer("Treble Korean Phonemizer", "TREBLE KO", language: "KO")]
    public class TrebleKoreanPhonemizer : TreblePhonemizer {
        public override void SetUp(Note[][] groups, UProject project, UTrack track) {
            base.SetUp(groups, project, track);
            KoreanPhonemizerUtil.RomanizeNotes(groups, false);   // sound changes between syllables, as DIFFS KO
        }

        protected override List<string>? FromLyric(string lyric, Note? prev) => Engine.Lexicon.Korean(lyric);
    }

    /// <summary>
    /// Phones written directly: each lyric is X-SAMPA (space-separated), or DiffSinger-style
    /// "lang/symbol" names (ja/k, en/aa, ...), mapped through the engine's tables.
    /// </summary>
    [Phonemizer("Treble X-SAMPA Phonemizer", "TREBLE")]
    public class TrebleXsampaPhonemizer : TreblePhonemizer {
        protected override List<string>? FromLyric(string lyric, Note? prev) {
            var o = new List<string>();
            foreach (var tok in lyric.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)) {
                if (tok.Contains('/')) {
                    var x = Engine.Lexicon.FromLangToken(tok);
                    if (x == null) {
                        return null;
                    }
                    o.AddRange(x);
                } else {
                    o.Add(tok);   // validated by the base class: invalid phones show as errors
                }
            }
            return o.Count == 0 ? null : o;
        }
    }
}
