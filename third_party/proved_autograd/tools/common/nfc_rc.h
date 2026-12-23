/* Holder counts shared by the language runtimes that count references (tools/phpfe/runtime for PHP, the Swift
 * prelude in tools/swiftfe for Swift). The count is an int64 in the object, at any offset the frontend chooses.
 *
 * Shared here:
 *   nfc_rc_retain   one more holder.
 *   nfc_rc_release  one holder fewer; 1 when the count reached zero, so the caller releases what the object holds.
 *                   A count at or below zero is left alone and reports 0 (PHP's drop_arr: a dead array is not
 *                   dropped twice).
 *   nfc_rc_shared   more than one holder: a writer must copy first (PHP's copy-on-write).
 *
 * Kept per frontend:
 *   - Destruction: the caller's drop hook (PHP drop_arr, Swift's destroy callback).
 *   - Re-entry: Swift holds the count at 1 while destroy runs, so a release inside deinit does not reach zero again.
 *     The caller does that (`*rc = 1` before the hook); this header does not.
 *   - Depth limit: PHP stops dropping nested arrays past depth 64 and leaves them counted; the caller decides.
 *   - PHP strings carry a shared flag, not a count; PHP references (PRef) use the same release as arrays.
 *   - mrbbc uses a tracing collector (MMTk), so it has no counts to share.
 */
#ifndef NFC_RC_H
#define NFC_RC_H

#include <stdint.h>

static inline void nfc_rc_retain(int64_t *rc) { ++*rc; }

static inline int nfc_rc_release(int64_t *rc) {
  if (*rc <= 0) return 0;
  return --*rc == 0;
}

static inline int nfc_rc_shared(const int64_t *rc) { return *rc > 1; }

#endif
