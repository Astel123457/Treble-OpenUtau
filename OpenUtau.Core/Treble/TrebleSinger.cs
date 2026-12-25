using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using OpenUtau.Classic;
using OpenUtau.Core.Ustx;
using Serilog;
using Engine = global::Nlsf;

namespace OpenUtau.Core.Treble {
    /// <summary>
    /// A Treble bank (singer_type: treble): character.txt / character.yaml for who it is, and
    /// profile.json / level.json / treble.yaml for the voice. Its phonemes are the engine's
    /// X-SAMPA phones, written by the Treble phonemizers; other phonemizers' symbols are not
    /// phones it can sing.
    /// </summary>
    public class TrebleSinger : USinger {
        public override string Id => voicebank.Id;
        public override string Name => voicebank.Name;
        public override Dictionary<string, string> LocalizedNames => voicebank.LocalizedNames;
        public override USingerType SingerType => USingerType.Treble;
        public override string BasePath => voicebank.BasePath;
        public override string Author => voicebank.Author;
        public override string Voice => voicebank.Voice;
        public override string Location => Path.GetDirectoryName(voicebank.File)!;
        public override string Web => voicebank.Web;
        public override string Version => voicebank.Version;
        public override string OtherInfo => voicebank.OtherInfo;
        public override IList<string> Errors => errors;
        public override string? Avatar => voicebank.Image == null ? null : Path.Combine(Location, voicebank.Image);
        public override byte[]? AvatarData => avatarData;
        public override string? Portrait => voicebank.Portrait == null ? null : Path.Combine(Location, voicebank.Portrait);
        public override float PortraitOpacity => voicebank.PortraitOpacity;
        public override int PortraitHeight => voicebank.PortraitHeight;
        public override string? Sample => voicebank.Sample == null ? null : Path.Combine(Location, voicebank.Sample);
        public override string DefaultPhonemizer => voicebank.DefaultPhonemizer;
        public override Encoding TextFileEncoding => voicebank.TextFileEncoding;
        public override IList<USubbank> Subbanks => subbanks;

        readonly Voicebank voicebank;
        readonly List<string> errors = new List<string>();
        readonly List<USubbank> subbanks = new List<USubbank>();
        byte[]? avatarData;

        public TrebleSinger(Voicebank voicebank) {
            this.voicebank = voicebank;
            found = true;
        }

        public override void EnsureLoaded() {
            if (!Loaded) {
                Reload();
            }
        }

        public override void Reload() {
            if (!Found) {
                return;
            }
            try {
                voicebank.Reload();
                subbanks.Clear();
                subbanks.Add(new USubbank(new Subbank() {
                    Prefix = string.Empty,
                    Suffix = string.Empty,
                    ToneRanges = new[] { "C1-B7" },
                }));
                avatarData = Avatar != null && File.Exists(Avatar) ? File.ReadAllBytes(Avatar) : null;
                loaded = true;
            } catch (Exception e) {
                Log.Error(e, $"Failed to load {voicebank.File}");
            }
        }

        /// <summary>Any phone the engine can sing (X-SAMPA with diacritics, affricates, "cl", "_").</summary>
        public override bool TryGetOto(string phoneme, out UOto oto) {
            if (!string.IsNullOrWhiteSpace(phoneme) && Engine.Lexicon.IsValid(phoneme.Trim(), out _)) {
                oto = UOto.OfDummy(phoneme);
                return true;
            }
            oto = null!;
            return false;
        }

        public override Dictionary<string, UOto> GetSuggestions(string text, bool isAlias) {
            bool all = string.IsNullOrEmpty(text);
            return Engine.Phones.Inventory
                .Where(p => all || p.StartsWith(text, StringComparison.Ordinal))
                .Distinct()
                .ToDictionary(p => p, p => UOto.OfDummy(p));
        }

        public override byte[]? LoadPortrait() => string.IsNullOrEmpty(Portrait) ? null : File.ReadAllBytes(Portrait);
        public override byte[]? LoadSample() => string.IsNullOrEmpty(Sample) ? null : File.ReadAllBytes(Sample);
    }
}
