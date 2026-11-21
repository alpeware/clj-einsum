(ns einsum.models.kokoro-phonemizer
  "M4a: Pure-Clojure Text -> Kokoro-82M IPA Phoneme Token-ID Frontend.

   Provides:
   - `kokoro-vocab`: exact Kokoro-82M v1.0 178-slot vocab map from `config.json`
   - `load-vocab`: loads vocab map from a Kokoro `config.json` file
   - `phonemes->input-ids`: maps a Kokoro IPA phoneme string into `[0 ... 0]` token IDs
     (matching `kokoro.model.KModel.forward` BOS/EOS `0` wrapping and `context_length=512`)
   - `text->phonemes`: zero-dependency pure-Clojure English text -> Kokoro IPA phonemizer
     combining a curated high-frequency + Bitecho/Hive lexicon, morphological inflection
     rules, and a deterministic English grapheme-to-phoneme (G2P) fallback."
  (:require [clojure.data.json :as json]
            [clojure.string :as str]))

(def ^:const MAX-CONTEXT-LENGTH
  "Maximum token sequence length (including BOS/EOS) for Kokoro-82M CustomALBERT."
  512)

(def kokoro-vocab
  "Exact Kokoro-82M v1.0 character -> token-ID vocabulary from `config.json`."
  {\; 1, \: 2, \, 3, \. 4, \! 5, \? 6,
   \— 9, \… 10, \" 11, \( 12, \) 13, \“ 14, \” 15, \space 16,
   \u0303 17, \ʣ 18, \ʥ 19, \ʦ 20, \ʨ 21, \ᵝ 22, \uAB67 23,
   \A 24, \I 25, \O 31, \Q 33, \S 35, \T 36, \W 39, \Y 41, \ᵊ 42,
   \a 43, \b 44, \c 45, \d 46, \e 47, \f 48, \h 50, \i 51, \j 52,
   \k 53, \l 54, \m 55, \n 56, \o 57, \p 58, \q 59, \r 60, \s 61,
   \t 62, \u 63, \v 64, \w 65, \x 66, \y 67, \z 68,
   \ɑ 69, \ɐ 70, \ɒ 71, \æ 72, \β 75, \ɔ 76, \ɕ 77, \ç 78,
   \ɖ 80, \ð 81, \ʤ 82, \ə 83, \ɚ 85, \ɛ 86, \ɜ 87, \ɟ 90,
   \ɡ 92, \ɥ 99, \ɨ 101, \ɪ 102, \ʝ 103, \ɯ 110, \ɰ 111,
   \ŋ 112, \ɳ 113, \ɲ 114, \ɴ 115, \ø 116, \ɸ 118, \θ 119,
   \œ 120, \ɹ 123, \ɾ 125, \ɻ 126, \ʁ 128, \ɽ 129, \ʂ 130,
   \ʃ 131, \ʈ 132, \ʧ 133, \ʊ 135, \ʋ 136, \ʌ 138, \ɣ 139,
   \ɤ 140, \χ 142, \ʎ 143, \ʒ 147, \ʔ 148,
   \ˈ 156, \ˌ 157, \ː 158, \ʰ 162, \ʲ 164,
   \↓ 169, \→ 171, \↗ 172, \↘ 173, \ᵻ 177})

(defn load-vocab
  "Loads the Kokoro `vocab` map (char -> int) from a `config.json` path."
  [config-json-path]
  (let [parsed (json/read-str (slurp config-json-path))]
    (into {}
          (for [[k v] (get parsed "vocab")
                :when (= 1 (count ^String k))]
            [(first k) (long v)]))))

(defn phonemes->input-ids
  "Converts a Kokoro IPA phoneme string into a vector of integer token IDs wrapped
   with BOS `0` and EOS `0`, matching `kokoro.model.KModel.forward`."
  ([phonemes]
   (phonemes->input-ids phonemes kokoro-vocab))
  ([^String phonemes vocab]
   (let [ids (into [] (keep #(get vocab %)) phonemes)]
     (when (> (+ (count ids) 2) MAX-CONTEXT-LENGTH)
       (throw (ex-info "Kokoro phoneme sequence exceeds MAX-CONTEXT-LENGTH (512)"
                       {:phoneme-count (count ids)
                        :max-phonemes (- MAX-CONTEXT-LENGTH 2)})))
     (into [0] (conj ids 0)))))

;; ---------------------------------------------------------------------------
;; Curated Kokoro American-English IPA Lexicon
;; Kokoro IPA shorthand: A=eɪ, I=aɪ, O=oʊ, W=aʊ, Y=ɔɪ
;; ---------------------------------------------------------------------------

(def ^:private lexicon
  {;; Bitecho / Hive / AI / Systems domain
   "bitecho" "bˈItɛkO"
   "hive" "hˈIv"
   "echo" "ˈɛkO"
   "kokoro" "kOkˈɔɹO"
   "clojure" "klˈOʒɚ"
   "einsum" "ˈInsʌm"
   "tensor" "tˈɛnsɚ"
   "tensors" "tˈɛnsɚz"
   "neural" "njˈʊɹəl"
   "model" "mˈɑdəl"
   "models" "mˈɑdəlz"
   "voice" "vˈYs"
   "voices" "vˈYsɪz"
   "speech" "spˈiʧ"
   "audio" "ˈɔdiO"
   "sound" "sˈWnd"
   "node" "nˈOd"
   "nodes" "nˈOdz"
   "peer" "pˈɪɹ"
   "peers" "pˈɪɹz"
   "network" "nˈɛtwɜɹk"
   "mesh" "mˈɛʃ"
   "swarm" "swˈɔɹm"
   "agent" "ˈAʤənt"
   "agents" "ˈAʤənts"
   "circle" "sˈɜɹkəl"
   "circles" "sˈɜɹkəlz"
   "manifest" "mˈænəfɛst"
   "chunk" "ʧˈʌŋk"
   "chunks" "ʧˈʌŋks"
   "stream" "stɹˈim"
   "streaming" "stɹˈimɪŋ"
   "browser" "bɹˈWzɚ"
   "webgpu" "wˈɛbʤipˈiju"
   "kernel" "kˈɜɹnəl"
   "kernels" "kˈɜɹnəlz"
   "local" "lˈOkəl"
   "private" "pɹˈIvət"
   "secure" "səkjˈʊɹ"
   "encrypted" "ɛnkɹˈɪptɪd"
   "protocol" "pɹˈOtəkɔl"
   "message" "mˈɛsɪʤ"
   "messages" "mˈɛsɪʤɪz"
   "channel" "ʧˈænəl"
   "channels" "ʧˈænəlz"
   "status" "stˈætəs"
   "online" "ˈɔnlIn"
   "offline" "ˈɔflIn"
   "ready" "ɹˈɛdi"
   "active" "ˈæktɪv"
   "running" "ɹˈʌnɪŋ"
   "complete" "kəmplˈit"
   "completed" "kəmplˈitɪd"
   "verified" "vˈɛɹəfId"
   "parity" "pˈæɹəti"
   "synthesis" "sˈɪnθəsɪs"
   "engine" "ˈɛnʤən"
   "system" "sˈɪstəm"
   "systems" "sˈɪstəmz"
   "data" "dˈAtə"
   "code" "kˈOd"
   "file" "fˈIl"
   "files" "fˈIlz"
   "server" "sˈɜɹvɚ"
   "client" "klˈIənt"
   "storage" "stˈɔɹɪʤ"
   "memory" "mˈɛməɹi"
   "speed" "spˈid"
   "fast" "fˈæst"
   "latency" "lˈAtənsi"
   "live" "lˈIv"

   ;; Greetings & common function words
   "hello" "həlˈO"
   "hi" "hˈI"
   "hey" "hˈA"
   "welcome" "wˈɛlkəm"
   "goodbye" "ɡʊdbˈI"
   "bye" "bˈI"
   "please" "plˈiz"
   "thank" "θˈæŋk"
   "thanks" "θˈæŋks"
   "yes" "jˈɛs"
   "no" "nˈO"
   "okay" "OkˈA"
   "ok" "OkˈA"
   "the" "ðə"
   "a" "ə"
   "an" "æn"
   "and" "ænd"
   "or" "ɔɹ"
   "but" "bʌt"
   "if" "ɪf"
   "then" "ðˈɛn"
   "else" "ˈɛls"
   "when" "wˈɛn"
   "where" "wˈɛɹ"
   "what" "wˈʌt"
   "which" "wˈɪʧ"
   "who" "hˈu"
   "why" "wˈI"
   "how" "hˈW"
   "from" "fɹˈʌm"
   "to" "tu"
   "of" "ʌv"
   "in" "ɪn"
   "on" "ɑn"
   "at" "æt"
   "by" "bˈI"
   "for" "fɔɹ"
   "with" "wɪð"
   "without" "wɪðˈWt"
   "about" "əbˈWt"
   "into" "ˈɪntu"
   "through" "θɹˈu"
   "over" "ˈOvɚ"
   "under" "ˈʌndɚ"
   "between" "bətwˈin"
   "after" "ˈæftɚ"
   "before" "bəfˈɔɹ"
   "during" "dˈʊɹɪŋ"
   "as" "æz"
   "is" "ɪz"
   "are" "ɑɹ"
   "was" "wʌz"
   "were" "wɜɹ"
   "be" "bi"
   "been" "bɪn"
   "being" "bˈiɪŋ"
   "have" "hˈæv"
   "has" "hˈæz"
   "had" "hˈæd"
   "do" "du"
   "does" "dʌz"
   "did" "dɪd"
   "done" "dˈʌn"
   "will" "wɪl"
   "would" "wʊd"
   "can" "kæn"
   "could" "kʊd"
   "should" "ʃʊd"
   "may" "mˈA"
   "might" "mˈIt"
   "must" "mˈʌst"
   "not" "nˈɑt"
   "don't" "dˈOnt"
   "can't" "kˈænt"
   "won't" "wˈOnt"
   "it's" "ɪts"
   "i'm" "ˈIm"
   "we're" "wˈɪɹ"
   "you're" "jˈʊɹ"
   "that's" "ðˈæts"
   "there's" "ðˈɛɹz"
   "i" "ˈI"
   "me" "mi"
   "my" "mˈI"
   "we" "wi"
   "us" "ʌs"
   "our" "ˈWɚ"
   "you" "ju"
   "your" "jʊɹ"
   "he" "hi"
   "him" "hɪm"
   "his" "hɪz"
   "she" "ʃi"
   "her" "hɜɹ"
   "it" "ɪt"
   "its" "ɪts"
   "they" "ðˈA"
   "them" "ðˈɛm"
   "their" "ðˈɛɹ"
   "this" "ðˈɪs"
   "that" "ðˈæt"
   "these" "ðˈiz"
   "those" "ðˈOz"
   "here" "hˈɪɹ"
   "there" "ðˈɛɹ"
   "all" "ˈɔl"
   "every" "ˈɛvɹi"
   "each" "ˈiʧ"
   "some" "sˈʌm"
   "any" "ˈɛni"
   "many" "mˈɛni"
   "more" "mˈɔɹ"
   "most" "mˈOst"
   "other" "ˈʌðɚ"
   "such" "sˈʌʧ"
   "only" "ˈOnli"
   "also" "ˈɔlsO"
   "just" "ʤˈʌst"
   "now" "nˈW"
   "very" "vˈɛɹi"
   "well" "wˈɛl"
   "good" "ɡˈʊd"
   "great" "ɡɹˈAt"
   "new" "nˈu"
   "first" "fˈɜɹst"
   "last" "lˈæst"
   "next" "nˈɛkst"
   "real" "ɹˈil"
   "true" "tɹˈu"
   "false" "fˈɔls"
   "full" "fˈʊl"
   "open" "ˈOpən"
   "close" "klˈOz"
   "start" "stˈɑɹt"
   "stop" "stˈɑp"
   "run" "ɹˈʌn"
   "work" "wˈɜɹk"
   "works" "wˈɜɹks"
   "working" "wˈɜɹkɪŋ"
   "make" "mˈAk"
   "made" "mˈAd"
   "use" "jˈuz"
   "using" "jˈuzɪŋ"
   "build" "bˈɪld"
   "built" "bˈɪlt"
   "send" "sˈɛnd"
   "sent" "sˈɛnt"
   "read" "ɹˈid"
   "write" "ɹˈIt"
   "check" "ʧˈɛk"
   "test" "tˈɛst"
   "tests" "tˈɛsts"
   "speak" "spˈik"
   "speaking" "spˈikɪŋ"
   "listen" "lˈɪsən"
   "hear" "hˈɪɹ"
   "say" "sˈA"
   "said" "sˈɛd"
   "know" "nˈO"
   "think" "θˈɪŋk"
   "see" "sˈi"
   "look" "lˈʊk"
   "time" "tˈIm"
   "day" "dˈA"
   "today" "tədˈA"
   "world" "wˈɜɹld"
   "people" "pˈipəl"
   "user" "jˈuzɚ"
   "name" "nˈAm"
   "way" "wˈA"
   "thing" "θˈɪŋ"
   "things" "θˈɪŋz"
   "part" "pˈɑɹt"
   "place" "plˈAs"
   "case" "kˈAs"
   "point" "pˈYnt"
   "right" "ɹˈIt"
   "left" "lˈɛft"
   "high" "hˈI"
   "low" "lˈO"
   "long" "lˈɔŋ"
   "short" "ʃˈɔɹt"
   "big" "bˈɪɡ"
   "small" "smˈɔl"
   "clear" "klˈɪɹ"
   "clean" "klˈin"
   "pure" "pjˈʊɹ"

   ;; Numbers
   "0" "zˈɪɹO"
   "1" "wˈʌn"
   "2" "tˈu"
   "3" "θɹˈi"
   "4" "fˈɔɹ"
   "5" "fˈIv"
   "6" "sˈɪks"
   "7" "sˈɛvən"
   "8" "ˈAt"
   "9" "nˈIn"
   "10" "tˈɛn"
   "11" "ɪlˈɛvən"
   "12" "twˈɛlv"
   "13" "θɜɹtˈin"
   "14" "fɔɹtˈin"
   "15" "fɪftˈin"
   "16" "sɪkstˈin"
   "17" "sɛvəntˈin"
   "18" "Atˈin"
   "19" "nIntˈin"
   "20" "twˈɛnti"
   "30" "θˈɜɹti"
   "40" "fˈɔɹti"
   "50" "fˈɪfti"
   "60" "sˈɪksti"
   "70" "sˈɛvənti"
   "80" "ˈAti"
   "90" "nˈInti"
   "100" "hˈʌndɹəd"
   "1000" "θˈWzənd"
   "zero" "zˈɪɹO"
   "one" "wˈʌn"
   "two" "tˈu"
   "three" "θɹˈi"
   "four" "fˈɔɹ"
   "five" "fˈIv"
   "six" "sˈɪks"
   "seven" "sˈɛvən"
   "eight" "ˈAt"
   "nine" "nˈIn"
   "ten" "tˈɛn"})

(def ^:private vowel-set #{\a \e \i \o \u \y})

(defn- g2p-fallback
  "Deterministic pure-Clojure English grapheme-to-phoneme fallback using Kokoro IPA."
  ^String [^String word]
  (let [n (.length word)
        silent-e? (and (> n 2)
                       (= \e (.charAt word (dec n)))
                       (not (vowel-set (.charAt word (- n 2))))
                       (some vowel-set (subs word 0 (- n 2))))
        limit (if silent-e? (dec n) n)
        sb (StringBuilder.)
        stressed? (volatile! false)
        emit-v! (fn [^String ph]
                  (when-not @stressed?
                    (.append sb \ˈ)
                    (vreset! stressed? true))
                  (.append sb ph))]
    (loop [i 0]
      (when (< i limit)
        (let [rem (- limit i)
              s3 (when (>= rem 3) (subs word i (+ i 3)))
              s2 (when (>= rem 2) (subs word i (+ i 2)))
              c (.charAt word i)
              next-c (when (< (inc i) limit) (.charAt word (inc i)))]
          (cond
            (= s3 "igh") (do (emit-v! "I") (recur (+ i 3)))
            (= s3 "tch") (do (.append sb "ʧ") (recur (+ i 3)))
            (= s3 "dge") (do (.append sb "ʤ") (recur (+ i 3)))
            (= s3 "ing") (do (emit-v! "ɪ") (.append sb "ŋ") (recur (+ i 3)))
            (= s2 "sh") (do (.append sb "ʃ") (recur (+ i 2)))
            (= s2 "ch") (do (.append sb "ʧ") (recur (+ i 2)))
            (= s2 "th") (do (.append sb "θ") (recur (+ i 2)))
            (= s2 "ph") (do (.append sb "f") (recur (+ i 2)))
            (= s2 "wh") (do (.append sb "w") (recur (+ i 2)))
            (= s2 "ng") (do (.append sb "ŋ") (recur (+ i 2)))
            (= s2 "ck") (do (.append sb "k") (recur (+ i 2)))
            (= s2 "qu") (do (.append sb "kw") (recur (+ i 2)))
            (= s2 "ee") (do (emit-v! "i") (recur (+ i 2)))
            (= s2 "ea") (do (emit-v! "i") (recur (+ i 2)))
            (= s2 "oo") (do (emit-v! "u") (recur (+ i 2)))
            (= s2 "ou") (do (emit-v! "W") (recur (+ i 2)))
            (= s2 "ow") (do (emit-v! "O") (recur (+ i 2)))
            (= s2 "ai") (do (emit-v! "A") (recur (+ i 2)))
            (= s2 "ay") (do (emit-v! "A") (recur (+ i 2)))
            (= s2 "oi") (do (emit-v! "Y") (recur (+ i 2)))
            (= s2 "oy") (do (emit-v! "Y") (recur (+ i 2)))
            (= s2 "oa") (do (emit-v! "O") (recur (+ i 2)))
            (= s2 "au") (do (emit-v! "ɔ") (recur (+ i 2)))
            (= s2 "aw") (do (emit-v! "ɔ") (recur (+ i 2)))
            (= s2 "ie") (do (emit-v! "i") (recur (+ i 2)))
            (= s2 "ar") (do (emit-v! "ɑɹ") (recur (+ i 2)))
            (= s2 "or") (do (emit-v! "ɔɹ") (recur (+ i 2)))
            (= s2 "er") (do (emit-v! "ɚ") (recur (+ i 2)))
            (= s2 "ir") (do (emit-v! "ɜɹ") (recur (+ i 2)))
            (= s2 "ur") (do (emit-v! "ɜɹ") (recur (+ i 2)))
            (and next-c (= c next-c) (not (vowel-set c)))
            (recur (inc i))
            :else
            (do
              (case c
                \a (emit-v! (if silent-e? "A" "æ"))
                \e (emit-v! (if silent-e? "i" "ɛ"))
                \i (emit-v! (if silent-e? "I" "ɪ"))
                \o (emit-v! (if silent-e? "O" "ɑ"))
                \u (emit-v! (if silent-e? "u" "ʌ"))
                \y (if (zero? i) (.append sb "j") (emit-v! "i"))
                \b (.append sb "b")
                \c (.append sb (if (#{\e \i \y} next-c) "s" "k"))
                \d (.append sb "d")
                \f (.append sb "f")
                \g (.append sb (if (#{\e \i \y} next-c) "ʤ" "ɡ"))
                \h (.append sb "h")
                \j (.append sb "ʤ")
                \k (.append sb "k")
                \l (.append sb "l")
                \m (.append sb "m")
                \n (.append sb "n")
                \p (.append sb "p")
                \q (.append sb "k")
                \r (.append sb "ɹ")
                \s (.append sb "s")
                \t (.append sb "t")
                \v (.append sb "v")
                \w (.append sb "w")
                \x (.append sb "ks")
                \z (.append sb "z")
                nil)
              (recur (inc i)))))))
    (.toString sb)))

(defn- phonemize-word
  ^String [^String raw-word]
  (let [w (str/lower-case raw-word)]
    (cond
      (contains? lexicon w) (get lexicon w)
      (re-matches #"\d+" w)
      (str/join " " (map #(get lexicon (str %) "") w))
      (and (> (count w) 4) (str/ends-with? w "tion"))
      (str (g2p-fallback (subs w 0 (- (count w) 4))) "ʃən")
      (and (> (count w) 4) (str/ends-with? w "sion"))
      (str (g2p-fallback (subs w 0 (- (count w) 4))) "ʒən")
      (and (> (count w) 4) (str/ends-with? w "ing")
           (contains? lexicon (subs w 0 (- (count w) 3))))
      (str (get lexicon (subs w 0 (- (count w) 3))) "ɪŋ")
      (and (> (count w) 3) (str/ends-with? w "ed")
           (contains? lexicon (subs w 0 (- (count w) 2))))
      (str (get lexicon (subs w 0 (- (count w) 2))) "d")
      (and (> (count w) 2) (str/ends-with? w "s")
           (contains? lexicon (subs w 0 (dec (count w)))))
      (str (get lexicon (subs w 0 (dec (count w)))) "z")
      (and (> (count w) 3) (str/ends-with? w "ly")
           (contains? lexicon (subs w 0 (- (count w) 2))))
      (str (get lexicon (subs w 0 (- (count w) 2))) "li")
      :else (g2p-fallback w))))

(def ^:private token-pattern
  #"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[.,!?;:—…\"()“”]")

(def ^:private no-space-before #{"." "," "!" "?" ";" ":" "…" ")" "”"})
(def ^:private no-space-after #{"(" "“"})

(defn text->phonemes
  "Converts an English text string into a Kokoro-82M IPA phoneme string
   using only characters present in `kokoro-vocab`."
  ^String [^String text]
  (let [tokens (re-seq token-pattern (str/trim (or text "")))]
    (loop [rem tokens
           prev nil
           sb (StringBuilder.)]
      (if (empty? rem)
        (.toString sb)
        (let [^String tok (first rem)
              punct? (and (= 1 (count tok))
                          (not (Character/isLetterOrDigit (.charAt tok 0))))
              ph (if punct? tok (phonemize-word tok))]
          (when (and prev
                     (not (no-space-before tok))
                     (not (no-space-after prev)))
            (.append sb \space))
          (.append sb ph)
          (recur (rest rem) tok sb))))))

(defn text->input-ids
  "End-to-end M4a convenience helper: English `text` -> `{:phonemes ... :input-ids [...]}`."
  ([text]
   (text->input-ids text kokoro-vocab))
  ([text vocab]
   (let [ph (text->phonemes text)]
     {:phonemes ph
      :input-ids (phonemes->input-ids ph vocab)})))
