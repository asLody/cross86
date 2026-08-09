#include <stdbool.h>
#include <stdint.h>

extern double floor(double);
extern double ceil(double);

#include "../vendor/softfloat-3e/include/SoftFloat-3e/platform.h"
#include "../vendor/softfloat-3e/include/SoftFloat-3e/softfloat.h"
#include "../vendor/softfloat-3e/src/internals.h"
#include "../vendor/softfloat-3e/src/specialize.h"

typedef struct cross86_x87_softfloat_result {
    uint64_t value;
    uint64_t precise_signif;
    uint16_t precise_signexp;
    uint8_t exception_flags;
    uint8_t c1;
    uint8_t denormal_input;
    uint8_t precise_valid;
    uint8_t reserved[4];
} cross86_x87_softfloat_result;

static inline bool cross86_extf80_eq(extFloat80_t lhs, extFloat80_t rhs) {
    return lhs.signExp == rhs.signExp && lhs.signif == rhs.signif;
}

static inline bool cross86_f64_is_subnormal(uint64_t bits) {
    return (bits & UINT64_C(0x7ff0000000000000)) == 0 &&
           (bits & UINT64_C(0x000fffffffffffff)) != 0;
}

static inline bool cross86_f64_is_fast_path_eligible(uint64_t bits) {
    uint64_t exp = bits & UINT64_C(0x7ff0000000000000);
    if (exp == UINT64_C(0x7ff0000000000000)) {
        return false;
    }
    return !cross86_f64_is_subnormal(bits);
}

static inline struct softfloat_state cross86_state_from_fcw(uint16_t fcw, bool force80) {
    struct softfloat_state state;
    state.detectTininess = softfloat_tininess_afterRounding;
    state.exceptionFlags = 0;
    state.roundingPrecision = 80;

    if (!force80) {
        switch ((fcw >> 8) & 3) {
            case 0: state.roundingPrecision = 32; break;
            case 2: state.roundingPrecision = 64; break;
            case 3: state.roundingPrecision = 80; break;
            default: state.roundingPrecision = 80; break;
        }
    }

    switch ((fcw >> 10) & 3) {
        case 0: state.roundingMode = softfloat_round_near_even; break;
        case 1: state.roundingMode = softfloat_round_min; break;
        case 2: state.roundingMode = softfloat_round_max; break;
        case 3: state.roundingMode = softfloat_round_minMag; break;
        default: state.roundingMode = softfloat_round_near_even; break;
    }

    return state;
}

static inline extFloat80_t cross86_ext80_from_f64(uint64_t bits, struct softfloat_state *state) {
    float64_t value;
    value.v = bits;
    return f64_to_extF80(state, value);
}

static inline extFloat80_t cross86_ext80_from_parts(uint64_t signif, uint16_t signexp) {
    extFloat80_t value;
    value.signif = signif;
    value.signExp = signexp;
    return value;
}

static inline double cross86_f64_from_bits(uint64_t bits) {
    union {
        uint64_t bits;
        double value;
    } raw;
    raw.bits = bits;
    return raw.value;
}

static inline uint64_t cross86_bits_from_f64(double value) {
    union {
        uint64_t bits;
        double value;
    } raw;
    raw.value = value;
    return raw.bits;
}

static inline double cross86_trunc(double value) {
    return value < 0.0 ? ceil(value) : floor(value);
}

static inline double cross86_fabs(double value) {
    return cross86_f64_from_bits(
        cross86_bits_from_f64(value) & UINT64_C(0x7fffffffffffffff));
}

static inline uint64_t cross86_abs_i64(int64_t value) {
    return value < 0 ? (uint64_t)(-(value + 1)) + 1 : (uint64_t)value;
}

static inline bool cross86_f64_rounded_away_from_zero(double input, double actual) {
    double toward_zero = cross86_trunc(input);
    return actual != toward_zero && cross86_fabs(actual) > cross86_fabs(toward_zero);
}

static inline int64_t cross86_sign_extend_int_result(uint64_t value, int width) {
    if (width == 8) {
        return (int64_t)value;
    }
    if (width == 2) {
        return (int64_t)(int16_t)(uint16_t)value;
    }
    return (int64_t)(int32_t)(uint32_t)value;
}

static inline bool cross86_int_rounded_away_from_zero(double input, uint64_t actual, int width) {
    double toward_zero = cross86_trunc(input);
    int64_t toward_zero_int;
    if (width == 8) {
        toward_zero_int = (int64_t)toward_zero;
    } else if (width == 2) {
        toward_zero_int = (int64_t)(int16_t)toward_zero;
    } else {
        toward_zero_int = (int64_t)(int32_t)toward_zero;
    }
    int64_t actual_int = cross86_sign_extend_int_result(actual, width);
    return actual_int != toward_zero_int &&
           cross86_abs_i64(actual_int) > cross86_abs_i64(toward_zero_int);
}

static inline uint_fast8_t cross86_round_mode_from_fcw(uint16_t fcw) {
    switch ((fcw >> 10) & 3) {
        case 0: return softfloat_round_near_even;
        case 1: return softfloat_round_min;
        case 2: return softfloat_round_max;
        case 3: return softfloat_round_minMag;
        default: return softfloat_round_near_even;
    }
}

static double cross86_round_f64(double value, uint_fast8_t round_mode) {
    switch (round_mode) {
        case softfloat_round_min:
            return floor(value);
        case softfloat_round_max:
            return ceil(value);
        case softfloat_round_minMag:
            return cross86_trunc(value);
        case softfloat_round_near_even:
        default: {
            double base = floor(value);
            double frac = value - base;
            if (frac < 0.5) {
                return base;
            }
            if (frac > 0.5) {
                return base + 1.0;
            }
            return (((int64_t)base & 1) == 0) ? base : (base + 1.0);
        }
    }
}

static bool cross86_try_fast_frndint_f64(
    uint64_t bits, uint16_t fcw, cross86_x87_softfloat_result *out) {
    if (!cross86_f64_is_fast_path_eligible(bits)) {
        return false;
    }
    double value = cross86_f64_from_bits(bits);
    double rounded = cross86_round_f64(value, cross86_round_mode_from_fcw(fcw));
    out->value = cross86_bits_from_f64(rounded);
    if (rounded != value) {
        out->exception_flags = softfloat_flag_inexact;
        if (rounded > value) {
            out->c1 = 1;
        }
    }
    return true;
}

static bool cross86_try_fast_fist_f64(
    uint64_t bits, uint16_t fcw, uint8_t width, uint8_t truncate, cross86_x87_softfloat_result *out) {
    if (!cross86_f64_is_fast_path_eligible(bits)) {
        return false;
    }

    double value = cross86_f64_from_bits(bits);
    uint_fast8_t round_mode = truncate ? softfloat_round_minMag : cross86_round_mode_from_fcw(fcw);
    double rounded = cross86_round_f64(value, round_mode);

    if (width == 8) {
        if (rounded < -9223372036854775808.0 || rounded > 9223372036854775807.0) {
            out->exception_flags = softfloat_flag_invalid;
            out->value = UINT64_C(0x8000000000000000);
            return true;
        }
        out->value = (uint64_t)(int64_t)rounded;
    } else if (width == 2) {
        if (rounded < -32768.0 || rounded > 32767.0) {
            out->exception_flags = softfloat_flag_invalid;
            out->value = UINT64_C(0x8000);
            return true;
        }
        out->value = (uint64_t)(uint16_t)(int16_t)rounded;
    } else {
        if (rounded < -2147483648.0 || rounded > 2147483647.0) {
            out->exception_flags = softfloat_flag_invalid;
            out->value = UINT64_C(0x80000000);
            return true;
        }
        out->value = (uint64_t)(uint32_t)(int32_t)rounded;
    }

    if (rounded != value) {
        out->exception_flags = softfloat_flag_inexact;
        if (!truncate && cross86_f64_rounded_away_from_zero(value, rounded)) {
            out->c1 = 1;
        }
    }
    return true;
}

static uint8_t cross86_c1_from_f64_bounds(extFloat80_t value, uint16_t fcw, uint64_t actual_bits) {
    struct softfloat_state low_state = cross86_state_from_fcw(fcw, false);
    low_state.roundingMode = softfloat_round_min;
    float64_t low = extF80_to_f64(&low_state, value);

    struct softfloat_state high_state = cross86_state_from_fcw(fcw, false);
    high_state.roundingMode = softfloat_round_max;
    float64_t high = extF80_to_f64(&high_state, value);

    bool sign = value.signExp >> 15;
    uint64_t away = sign ? low.v : high.v;
    return (low.v != high.v && actual_bits == away) ? 1 : 0;
}

static inline uint64_t cross86_f64_bits_from_ext80(
    extFloat80_t value, uint16_t fcw, uint8_t *exception_flags, uint8_t *c1) {
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    float64_t out = extF80_to_f64(&state, value);
    *exception_flags = state.exceptionFlags;
    *c1 = 0;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        *c1 = cross86_c1_from_f64_bounds(value, fcw, out.v);
    }
    return out.v;
}

static inline uint_fast32_t cross86_commonNaNToF32UI(const struct commonNaN *aPtr) {
    return (uint_fast32_t)aPtr->sign << 31 | UINT32_C(0x7FC00000) | (uint_fast32_t)(aPtr->v64 >> 41);
}

static inline uint32_t cross86_shiftRightJam32(uint32_t value, uint_fast16_t dist) {
    if (!dist) {
        return value;
    }
    return (dist < 31)
        ? (value >> dist) | ((uint32_t)(value << ((~dist + 1) & 31)) != 0)
        : (value != 0);
}

static inline uint32_t cross86_roundPackToF32_bits(
    struct softfloat_state *state, bool sign, int_fast16_t exp, uint_fast32_t sig) {
    uint_fast8_t roundingMode = state->roundingMode;
    bool roundNearEven = roundingMode == softfloat_round_near_even;
    uint_fast8_t roundIncrement = 0x40;
    if (!roundNearEven && (roundingMode != softfloat_round_near_maxMag)) {
        roundIncrement =
            (roundingMode == (sign ? softfloat_round_min : softfloat_round_max)) ? 0x7F : 0;
    }
    uint_fast8_t roundBits = sig & 0x7F;

    if (0xFD <= (unsigned int)exp) {
        if (exp < 0) {
            bool isTiny =
                (state->detectTininess == softfloat_tininess_beforeRounding) ||
                (exp < -1) || (sig + roundIncrement < UINT32_C(0x80000000));
            sig = cross86_shiftRightJam32(sig, -exp);
            exp = 0;
            roundBits = sig & 0x7F;
            if (isTiny && roundBits) {
                softfloat_raiseFlags(state, softfloat_flag_underflow);
            }
        } else if ((0xFD < exp) || (UINT32_C(0x80000000) <= sig + roundIncrement)) {
            softfloat_raiseFlags(state, softfloat_flag_overflow | softfloat_flag_inexact);
            return packToF32UI(sign, 0xFF, 0) - !roundIncrement;
        }
    }

    sig = (sig + roundIncrement) >> 7;
    if (roundBits) {
        state->exceptionFlags |= softfloat_flag_inexact;
    }
    sig &= ~(uint_fast32_t)(!(roundBits ^ 0x40) & roundNearEven);
    if (!sig) {
        exp = 0;
    }
    return packToF32UI(sign, exp, sig);
}

static inline uint32_t cross86_f32_bits_from_ext80_with_state(
    extFloat80_t value, struct softfloat_state *state) {
    union { struct extFloat80M s; extFloat80_t f; } uA;
    uint_fast16_t uiA64;
    uint_fast64_t uiA0;
    bool sign;
    int_fast32_t exp;
    uint_fast64_t sig;
    struct commonNaN commonNaN;
    uint_fast32_t sig32;

    uA.f = value;
    uiA64 = uA.s.signExp;
    uiA0 = uA.s.signif;
    sign = signExtF80UI64(uiA64);
    exp = expExtF80UI64(uiA64);
    sig = uiA0;

    if (exp == 0x7FFF) {
        if (sig & UINT64_C(0x7FFFFFFFFFFFFFFF)) {
            softfloat_extF80UIToCommonNaN(state, uiA64, uiA0, &commonNaN);
            return (uint32_t)cross86_commonNaNToF32UI(&commonNaN);
        }
        return packToF32UI(sign, 0xFF, 0);
    }

    sig32 = (uint_fast32_t)softfloat_shortShiftRightJam64(sig, 33);
    if (!(exp | sig32)) {
        return packToF32UI(sign, 0, 0);
    }

    exp -= 0x3F81;
    if (sizeof(int_fast16_t) < sizeof(int_fast32_t) && exp < -0x1000) {
        exp = -0x1000;
    }
    return cross86_roundPackToF32_bits(state, sign, exp, sig32);
}

static uint8_t cross86_c1_from_f32_bounds(extFloat80_t value, uint16_t fcw, uint32_t actual_bits) {
    struct softfloat_state low_state = cross86_state_from_fcw(fcw, false);
    low_state.roundingMode = softfloat_round_min;
    uint32_t low = cross86_f32_bits_from_ext80_with_state(value, &low_state);

    struct softfloat_state high_state = cross86_state_from_fcw(fcw, false);
    high_state.roundingMode = softfloat_round_max;
    uint32_t high = cross86_f32_bits_from_ext80_with_state(value, &high_state);

    bool sign = value.signExp >> 15;
    uint32_t away = sign ? low : high;
    return (low != high && actual_bits == away) ? 1 : 0;
}

static inline uint32_t cross86_f32_bits_from_ext80(
    extFloat80_t value, uint16_t fcw, uint8_t *exception_flags, uint8_t *c1) {
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    uint32_t out = cross86_f32_bits_from_ext80_with_state(value, &state);
    *exception_flags = state.exceptionFlags;
    *c1 = 0;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        *c1 = cross86_c1_from_f32_bounds(value, fcw, out);
    }
    return out;
}

static inline extFloat80_t cross86_ext80_from_i64(int64_t value) {
    union { struct extFloat80M s; extFloat80_t f; } out;
    uint64_t magnitude;
    uint_fast16_t signExp = 0;

    if (!value) {
        out.s.signExp = 0;
        out.s.signif = 0;
        return out.f;
    }

    bool sign = value < 0;
    magnitude = sign ? (~(uint64_t)value + 1) : (uint64_t)value;
    int_fast8_t shiftDist = softfloat_countLeadingZeros64(magnitude);
    signExp = (sign ? UINT16_C(0x8000) : 0) | (uint_fast16_t)(0x403E - shiftDist);

    out.s.signExp = signExp;
    out.s.signif = magnitude << shiftDist;
    return out.f;
}

static uint8_t cross86_c1_from_ext80_bounds(
    uint64_t bits,
    uint16_t fcw,
    bool force80,
    extFloat80_t actual,
    extFloat80_t (*op)(struct softfloat_state *, extFloat80_t)) {
    struct softfloat_state low_state = cross86_state_from_fcw(fcw, force80);
    low_state.roundingMode = softfloat_round_min;
    extFloat80_t low = op(&low_state, cross86_ext80_from_f64(bits, &low_state));

    struct softfloat_state high_state = cross86_state_from_fcw(fcw, force80);
    high_state.roundingMode = softfloat_round_max;
    extFloat80_t high = op(&high_state, cross86_ext80_from_f64(bits, &high_state));

    return (!cross86_extf80_eq(low, high) && cross86_extf80_eq(actual, high)) ? 1 : 0;
}

static uint8_t cross86_c1_from_ext80_input_bounds(
    extFloat80_t input,
    uint16_t fcw,
    bool force80,
    extFloat80_t actual,
    extFloat80_t (*op)(struct softfloat_state *, extFloat80_t)) {
    struct softfloat_state low_state = cross86_state_from_fcw(fcw, force80);
    low_state.roundingMode = softfloat_round_min;
    extFloat80_t low = op(&low_state, input);

    struct softfloat_state high_state = cross86_state_from_fcw(fcw, force80);
    high_state.roundingMode = softfloat_round_max;
    extFloat80_t high = op(&high_state, input);

    return (!cross86_extf80_eq(low, high) && cross86_extf80_eq(actual, high)) ? 1 : 0;
}

cross86_x87_softfloat_result cross86_sf_fsqrt_f64(uint64_t bits, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    extFloat80_t input = cross86_ext80_from_f64(bits, &state);
    extFloat80_t result = extF80_sqrt(&state, input);
    uint8_t ignored_flags = 0;
    uint8_t ignored_c1 = 0;

    out.value = cross86_f64_bits_from_ext80(result, fcw, &ignored_flags, &ignored_c1);
    out.exception_flags = state.exceptionFlags;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        out.c1 = cross86_c1_from_ext80_bounds(bits, fcw, false, result, extF80_sqrt);
    }
    out.denormal_input = cross86_f64_is_subnormal(bits) ? 1 : 0;
    out.precise_signif = result.signif;
    out.precise_signexp = result.signExp;
    out.precise_valid = 1;
    return out;
}

cross86_x87_softfloat_result cross86_sf_fsqrt_ext80(uint64_t signif, uint16_t signexp, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    extFloat80_t input = cross86_ext80_from_parts(signif, signexp);
    extFloat80_t result = extF80_sqrt(&state, input);
    uint8_t ignored_flags = 0;
    uint8_t ignored_c1 = 0;

    out.value = cross86_f64_bits_from_ext80(result, fcw, &ignored_flags, &ignored_c1);
    out.exception_flags = state.exceptionFlags;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        out.c1 = cross86_c1_from_ext80_input_bounds(input, fcw, false, result, extF80_sqrt);
    }
    out.denormal_input = ((signexp & UINT16_C(0x7FFF)) == 0 && signif != 0) ? 1 : 0;
    out.precise_signif = result.signif;
    out.precise_signexp = result.signExp;
    out.precise_valid = 1;
    return out;
}

cross86_x87_softfloat_result cross86_sf_frndint_f64(uint64_t bits, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, true);
    extFloat80_t input = cross86_ext80_from_f64(bits, &state);
    extFloat80_t result = extF80_roundToInt(&state, input, state.roundingMode, true);
    uint8_t ignored_flags = 0;
    uint8_t ignored_c1 = 0;

    out.value = cross86_f64_bits_from_ext80(result, fcw, &ignored_flags, &ignored_c1);
    out.exception_flags = state.exceptionFlags;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        out.c1 = cross86_f64_rounded_away_from_zero(
            cross86_f64_from_bits(bits),
            cross86_f64_from_bits(out.value));
    }
    out.denormal_input = cross86_f64_is_subnormal(bits) ? 1 : 0;
    return out;
}

cross86_x87_softfloat_result cross86_sf_frndint_ext80(uint64_t signif, uint16_t signexp, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, true);
    extFloat80_t input = cross86_ext80_from_parts(signif, signexp);
    extFloat80_t result = extF80_roundToInt(&state, input, state.roundingMode, true);
    uint8_t ignored_flags = 0;
    uint8_t ignored_c1 = 0;

    out.value = cross86_f64_bits_from_ext80(result, fcw, &ignored_flags, &ignored_c1);
    out.exception_flags = state.exceptionFlags;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid)) {
        out.c1 = cross86_f64_rounded_away_from_zero(
            cross86_f64_from_bits(cross86_f64_bits_from_ext80(input, fcw, &ignored_flags, &ignored_c1)),
            cross86_f64_from_bits(out.value));
    }
    out.denormal_input = ((signexp & UINT16_C(0x7FFF)) == 0 && signif != 0) ? 1 : 0;
    out.precise_signif = result.signif;
    out.precise_signexp = result.signExp;
    out.precise_valid = 1;
    return out;
}

cross86_x87_softfloat_result cross86_sf_fist_f64(
    uint64_t bits, uint16_t fcw, uint8_t width, uint8_t truncate) {
    cross86_x87_softfloat_result out = {0};
    if (cross86_try_fast_fist_f64(bits, fcw, width, truncate, &out)) {
        return out;
    }
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    uint_fast8_t round_mode = truncate ? softfloat_round_minMag : state.roundingMode;
    extFloat80_t input = cross86_ext80_from_f64(bits, &state);

    if (width == 8) {
        int_fast64_t value = extF80_to_i64(&state, input, round_mode, true);
        out.value = (uint64_t)value;
    } else {
        int_fast32_t value = extF80_to_i32(&state, input, round_mode, true);
        if (width == 2 && !(state.exceptionFlags & softfloat_flag_invalid) &&
            (value > INT16_MAX || value < INT16_MIN)) {
            state.exceptionFlags |= softfloat_flag_invalid;
            out.value = UINT64_C(0x8000);
        } else {
            out.value = (uint64_t)(uint32_t)value;
        }
    }

    out.exception_flags = state.exceptionFlags;
    out.denormal_input = cross86_f64_is_subnormal(bits) ? 1 : 0;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid) &&
        !truncate) {
        out.c1 = cross86_int_rounded_away_from_zero(
            cross86_f64_from_bits(bits),
            out.value,
            width);
    }
    return out;
}

cross86_x87_softfloat_result cross86_sf_fist_ext80(
    uint64_t signif, uint16_t signexp, uint16_t fcw, uint8_t width, uint8_t truncate) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, true);
    uint_fast8_t round_mode = truncate ? softfloat_round_minMag : state.roundingMode;
    extFloat80_t input = cross86_ext80_from_parts(signif, signexp);

    if (width == 8) {
        out.value = (uint64_t)extF80_to_i64(&state, input, round_mode, true);
    } else {
        int_fast32_t value = extF80_to_i32(&state, input, round_mode, true);
        if (width == 2 && !(state.exceptionFlags & softfloat_flag_invalid) &&
            (value > INT16_MAX || value < INT16_MIN)) {
            state.exceptionFlags |= softfloat_flag_invalid;
            out.value = UINT64_C(0x8000);
        } else {
            out.value = (uint64_t)(uint32_t)value;
        }
    }

    out.exception_flags = state.exceptionFlags;
    out.denormal_input = ((signexp & UINT16_C(0x7FFF)) == 0 && signif != 0) ? 1 : 0;
    if ((state.exceptionFlags & softfloat_flag_inexact) &&
        !(state.exceptionFlags & softfloat_flag_invalid) &&
        !truncate) {
        struct softfloat_state trunc_state = cross86_state_from_fcw(fcw, true);
        int64_t toward_zero = extF80_to_i64(
            &trunc_state, input, softfloat_round_minMag, false);
        int64_t actual = cross86_sign_extend_int_result(out.value, width);
        out.c1 = actual != toward_zero &&
                 cross86_abs_i64(actual) > cross86_abs_i64(toward_zero);
    }
    return out;
}

cross86_x87_softfloat_result cross86_sf_store_f64_from_ext80(
    uint64_t signif, uint16_t signexp, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    extFloat80_t value;
    uint8_t collapse_flags = 0;
    uint8_t collapse_c1 = 0;

    value.signif = signif;
    value.signExp = signexp;
    out.value = cross86_f64_bits_from_ext80(value, fcw, &collapse_flags, &collapse_c1);
    out.exception_flags = collapse_flags;
    out.c1 = collapse_c1;
    return out;
}

cross86_x87_softfloat_result cross86_sf_store_f32_from_f64(uint64_t bits, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    struct softfloat_state state = cross86_state_from_fcw(fcw, false);
    extFloat80_t value = cross86_ext80_from_f64(bits, &state);
    out.value = cross86_f32_bits_from_ext80(value, fcw, &out.exception_flags, &out.c1);
    out.denormal_input = cross86_f64_is_subnormal(bits) ? 1 : 0;
    return out;
}

cross86_x87_softfloat_result cross86_sf_store_f32_from_ext80(
    uint64_t signif, uint16_t signexp, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    extFloat80_t value;

    value.signif = signif;
    value.signExp = signexp;
    out.value = cross86_f32_bits_from_ext80(value, fcw, &out.exception_flags, &out.c1);
    out.denormal_input = ((signexp & UINT16_C(0x7FFF)) == 0 && signif != 0) ? 1 : 0;
    return out;
}

cross86_x87_softfloat_result cross86_sf_load_i64_to_f64(uint64_t bits, uint16_t fcw) {
    cross86_x87_softfloat_result out = {0};
    extFloat80_t value = cross86_ext80_from_i64((int64_t)bits);
    uint8_t ignored_flags = 0;
    uint8_t ignored_c1 = 0;

    out.value = cross86_f64_bits_from_ext80(value, fcw, &ignored_flags, &ignored_c1);
    out.precise_signif = value.signif;
    out.precise_signexp = value.signExp;
    out.precise_valid = 1;
    return out;
}
