#include <opencv2/opencv.hpp>
#include <vector>
#include <fstream>
#include <cmath>
#include <limits>
#include <algorithm>
#include <iostream>
#include "json.hpp"

using namespace cv;
using namespace std;
using json = nlohmann::json;

struct Point2D {
    double x, y;
};

inline double dist2(const Point2D& a, const Point2D& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return dx * dx + dy * dy;
}

// ── Morphological skeleton ─────────────────────────────────────────────────────
// Reduces thick lines to 1px centerlines so findContours traces the actual
// stroke path, not the outer boundary of a thick blob.
Mat morphological_skeleton(const Mat& binary) {
    Mat skel   = Mat::zeros(binary.size(), CV_8U);
    Mat temp   = binary.clone();
    Mat eroded, opened, temp_skel;
    Mat kernel = getStructuringElement(MORPH_CROSS, Size(3, 3));
    while (true) {
        erode(temp, eroded, kernel);
        dilate(eroded, opened, kernel);
        subtract(temp, opened, temp_skel);
        bitwise_or(skel, temp_skel, skel);
        temp = eroded.clone();
        if (countNonZero(temp) == 0) break;
    }
    return skel;
}

// ── Moving-average smooth ──────────────────────────────────────────────────────
// Light smoothing to reduce pixel-staircase zigzag on diagonal lines.
// Skeleton points are already 1px apart so a small window (5) is enough.
// Do NOT resample after this — the resampling collapses skeleton strokes
// because smoothing makes consecutive pts nearly identical (zero-length segs).
vector<Point2D> smooth_stroke(const vector<Point2D>& pts, int window = 5) {
    if ((int)pts.size() < window) return pts;
    vector<Point2D> out;
    out.reserve(pts.size());
    int half = window / 2;
    for (int i = 0; i < (int)pts.size(); i++) {
        int start = max(0, i - half);
        int end   = min((int)pts.size(), i + half + 1);
        double sx = 0, sy = 0;
        for (int j = start; j < end; j++) { sx += pts[j].x; sy += pts[j].y; }
        int count = end - start;
        out.push_back({ sx / count, sy / count });
    }
    return out;
}

int main(int argc, char* argv[]) {
    // ── 1. Load image ──────────────────────────────────────────────────────────
    string input_file  = (argc > 1) ? argv[1] : "output_small.jpg";
    string output_file = (argc > 2) ? argv[2] : "robot_strokes.json";

    Mat img = imread(input_file, IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "ERROR: Could not open image: " << input_file << "\n";
        return -1;
    }
    int h = img.rows, w = img.cols;
    cout << "Image size: " << w << " x " << h << "\n";

    // ── 2. Binarise (dark pixels = ink) ───────────────────────────────────────
    Mat binary;
    threshold(img, binary, 200, 255, THRESH_BINARY_INV);

    // ── 3. Skeletonize ────────────────────────────────────────────────────────
    // Reduces every line to a 1px centerline. Without this, findContours
    // traces the perimeter of thick blobs — the robot draws hollow outlines
    // of lines instead of the lines themselves.
    cout << "Skeletonizing...\n";
    Mat skel = morphological_skeleton(binary);
    cout << "Done. Skeleton pixels: " << countNonZero(skel) << "\n";

    // ── 4. Extract contours from skeleton ─────────────────────────────────────
    vector<vector<Point>> raw_contours;
    findContours(skel, raw_contours, RETR_LIST, CHAIN_APPROX_NONE);
    cout << "Raw contours: " << raw_contours.size() << "\n";

    // ── 5. Filter and smooth (pixel space), then normalise ────────────────────
    // NOTE: No resampling. Skeleton pts are ~1px apart already. Resampling
    // after smoothing causes near-zero-length segments to be silently dropped,
    // which collapses strokes to almost nothing.
    const int min_pixels = 5;   // drop contours shorter than this
    const int smooth_win = 5;   // moving-average window — keep small (3–7)

    vector<vector<Point2D>> strokes;
    strokes.reserve(raw_contours.size());

    for (auto& contour : raw_contours) {
        if ((int)contour.size() < min_pixels) continue;

        vector<Point2D> stroke_px;
        stroke_px.reserve(contour.size());
        for (auto& p : contour)
            stroke_px.push_back({ (double)p.x, (double)p.y });

        // Light smooth to reduce staircase on diagonal edges
        stroke_px = smooth_stroke(stroke_px, smooth_win);

        if ((int)stroke_px.size() < 2) continue;

        // Normalise to [0,1]
        vector<Point2D> stroke;
        stroke.reserve(stroke_px.size());
        for (auto& p : stroke_px)
            stroke.push_back({ p.x / (double)(w - 1), p.y / (double)(h - 1) });

        strokes.push_back(move(stroke));
    }

    cout << "Strokes after filtering: " << strokes.size() << "\n";
    cout << "Total waypoints: " << [&]{ size_t n=0; for(auto& s:strokes) n+=s.size(); return n; }() << "\n";

    // ── 6. Greedy inter-stroke ordering ───────────────────────────────────────
    size_t N = strokes.size();
    vector<bool> used(N, false);
    vector<vector<Point2D>> ordered;
    ordered.reserve(N);

    used[0] = true;
    ordered.push_back(strokes[0]);

    for (size_t i = 1; i < N; i++) {
        const Point2D& pen = ordered.back().back();
        double best_dist = numeric_limits<double>::max();
        int    best_idx  = -1;
        bool   best_flip = false;

        for (size_t j = 0; j < N; j++) {
            if (used[j]) continue;
            double d_front = dist2(pen, strokes[j].front());
            double d_back  = dist2(pen, strokes[j].back());
            if (d_front < best_dist) { best_dist = d_front; best_idx = (int)j; best_flip = false; }
            if (d_back  < best_dist) { best_dist = d_back;  best_idx = (int)j; best_flip = true;  }
        }

        if (best_idx < 0) break;
        used[best_idx] = true;
        if (best_flip) reverse(strokes[best_idx].begin(), strokes[best_idx].end());
        ordered.push_back(move(strokes[best_idx]));
    }

    cout << "Ordered strokes: " << ordered.size() << "\n";

    // ── 7. Serialise to JSON ──────────────────────────────────────────────────
    json output;
    output["meta"] = {
        {"source",        input_file},
        {"width",         w},
        {"height",        h},
        {"units",         "normalized"},
        {"smooth_window", smooth_win}
    };

    output["strokes"] = json::array();
    for (size_t i = 0; i < ordered.size(); i++) {
        json stroke;
        stroke["id"]   = i;
        stroke["path"] = json::array();
        for (auto& p : ordered[i])
            stroke["path"].push_back({ p.x, p.y });
        output["strokes"].push_back(stroke);
    }

    ofstream file(output_file);
    if (!file.is_open()) {
        cerr << "ERROR: Could not write to " << output_file << "\n";
        return -1;
    }
    file << output.dump(2);
    file.close();

    cout << "Saved " << ordered.size() << " strokes to " << output_file << "\n";
    return 0;
}