#include "../exercise.h"
#include <cstring>
// READ: 类模板 <https://zh.cppreference.com/w/cpp/language/class_template>

template<class T>
struct Tensor4D {
    unsigned int shape[4];
    T *data;

    Tensor4D(unsigned int const shape_[4], T const *data_) {
        for (int i = 0; i < 4; ++i) {
            shape[i] = shape_[i];
        }
        unsigned int size = shape[0] * shape[1] * shape[2] * shape[3];
        // TODO: 填入正确的 shape 并计算 size
        data = new T[size];
        std::memcpy(data, data_, size * sizeof(T));
    }
    ~Tensor4D() {
        delete[] data;
    }

    // 为了保持简单，禁止复制和移动
    Tensor4D(Tensor4D const &) = delete;
    Tensor4D(Tensor4D &&) noexcept = delete;

#define COUT_4(idx) "[" << idx[0] << "," << idx[1] << "," << idx[2] << "," << idx[3] << "]"
    // 这个加法需要支持“单向广播”。
    // 具体来说，`others` 可以具有与 `this` 不同的形状，形状不同的维度长度必须为 1。
    // `others` 长度为 1 但 `this` 长度不为 1 的维度将发生广播计算。
    // 例如，`this` 形状为 `[1, 2, 3, 4]`，`others` 形状为 `[1, 2, 1, 4]`，
    // 则 `this` 与 `others` 相加时，3 个形状为 `[1, 2, 1, 4]` 的子张量各自与 `others` 对应项相加。
    Tensor4D &operator+=(Tensor4D const &others) {
        // TODO: 实现单向广播的加法
        std::cout << "<=========>\nshape: " << COUT_4(shape) << " vs " << COUT_4(others.shape) << "\n";
        for (int i = 0; i < shape[0] * shape[1] * shape[2] * shape[3]; ++i) {

            #define SHOULD_BROADCAST(d) (others.shape[d] == 1 && shape[d] != 1)

            #define PROCESS_IDX(d)       \
                idx[d] = (t % shape[d]); \
                t /= shape[d];

            #define PROCESS_OTHERS_IDX(d)                                                                     \
                others_idx += idx[d] * (SHOULD_BROADCAST(d) ? 0 : t);                                         \
                std::cout << d << (SHOULD_BROADCAST(d) ? "!" : " ") << ' ' << t << ' ' << others_idx << "\n"; \
                t *= (SHOULD_BROADCAST(d) ? 1 : shape[d]);


            unsigned int idx[4], t;
            t = i;
            PROCESS_IDX(3);
            PROCESS_IDX(2);
            PROCESS_IDX(1);
            PROCESS_IDX(0);
            t = 1;
            unsigned int others_idx = 0;
            PROCESS_OTHERS_IDX(3);
            PROCESS_OTHERS_IDX(2);
            PROCESS_OTHERS_IDX(1);
            PROCESS_OTHERS_IDX(0);
            std::cout << "i: " << i << ", idx: " << COUT_4(idx) << ", others_idx: " << others_idx << "\n";
            data[i] += others.data[others_idx];
        }
        return *this;
    }
};

// ---- 不要修改以下代码 ----
int main(int argc, char **argv) {
    {
        unsigned int shape[]{1, 2, 3, 4};
        // clang-format off
        int data[]{
             1,  2,  3,  4,
             5,  6,  7,  8,
             9, 10, 11, 12,

            13, 14, 15, 16,
            17, 18, 19, 20,
            21, 22, 23, 24};
        // clang-format on
        auto t0 = Tensor4D(shape, data);
        auto t1 = Tensor4D(shape, data);
        t0 += t1;
        for (auto i = 0u; i < sizeof(data) / sizeof(*data); ++i) {
            ASSERT(t0.data[i] == data[i] * 2, "Tensor doubled by plus its self.");
        }
    }
    {
        unsigned int s0[]{1, 2, 3, 4};
        // clang-format off
        float d0[]{
            1, 1, 1, 1,
            2, 2, 2, 2,
            3, 3, 3, 3,

            4, 4, 4, 4,
            5, 5, 5, 5,
            6, 6, 6, 6};
        // clang-format on
        unsigned int s1[]{1, 2, 3, 1};
        // clang-format off
        float d1[]{
            6,
            5,
            4,

            3,
            2,
            1};
        // clang-format on

        auto t0 = Tensor4D(s0, d0);
        auto t1 = Tensor4D(s1, d1);
        t0 += t1;
        for (auto i = 0u; i < sizeof(d0) / sizeof(*d0); ++i) {
            ASSERT(t0.data[i] == 7.f, "Every element of t0 should be 7 after adding t1 to it.");
        }
    }
    {
        unsigned int s0[]{1, 2, 3, 4};
        // clang-format off
        double d0[]{
             1,  2,  3,  4,
             5,  6,  7,  8,
             9, 10, 11, 12,

            13, 14, 15, 16,
            17, 18, 19, 20,
            21, 22, 23, 24};
        // clang-format on
        unsigned int s1[]{1, 1, 1, 1};
        double d1[]{1};

        auto t0 = Tensor4D(s0, d0);
        auto t1 = Tensor4D(s1, d1);
        t0 += t1;
        for (auto i = 0u; i < sizeof(d0) / sizeof(*d0); ++i) {
            ASSERT(t0.data[i] == d0[i] + 1, "Every element of t0 should be incremented by 1 after adding t1 to it.");
        }
    }
}
