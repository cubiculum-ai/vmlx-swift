// Copyright © 2023-2024 Apple Inc.
template <typename T>
[[kernel]] void arange(
    constant const T& start,
    constant const T& step,
    device T* out,
    uint index [[thread_position_in_grid]]) {
  if constexpr (metal::is_same_v<T, int64_t>) {
    // index * step can overflow when every output fits. Wrap in uint64_t.
    out[index] = as_type<int64_t>(
        as_type<uint64_t>(start) + uint64_t(index) * as_type<uint64_t>(step));
  } else {
    out[index] = start + index * step;
  }
}
