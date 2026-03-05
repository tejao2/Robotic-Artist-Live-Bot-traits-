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

// Squared Euclidean distance between two normalized points
inline double dist2(const Point2D& a, const Point2D& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return dx * dx + dy * dy;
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

    int h = img.rows;
    int w = img.cols;
    cout << "Image size: " << w << " x " << h << "\n";

    // ── 2. Binarise (dark pixels = ink) ───────────────────────────────────────
    //    The sketch from main.py is nearly white background / black lines.
    //    THRESH_BINARY_INV makes ink pixels white (255) for findContours.
    Mat binary;
    threshold(img, binary, 200, 255, THRESH_BINARY_INV);

    // Optional: thin isolated noise by removing very small blobs
    // (comment out if you want every pixel)
    // Mat kernel = getStructuringElement(MORPH_RECT, Size(2,2));
    // morphologyEx(binary, binary, MORPH_OPEN, kernel);

    // ── 3. Extract contours ────────────────────────────────────────────────────
    //    RETR_LIST       : flat list, no hierarchy needed
    //    CHAIN_APPROX_NONE: every pixel along each contour (no skipping)
    vector<vector<Point>> raw_contours;
    findContours(binary, raw_contours, RETR_LIST, CHAIN_APPROX_NONE);
    cout << "Raw contours found: " << raw_contours.size() << "\n";

    // ── 4. Filter tiny contours (noise) and convert to normalised Point2D ─────
    //    Adjust min_pixels to taste: higher = skip finer details.
    const int min_pixels = 3;

    vector<vector<Point2D>> strokes;
    strokes.reserve(raw_contours.size());

    for (auto& contour : raw_contours) {
        if ((int)contour.size() < min_pixels) continue;

        vector<Point2D> stroke;
        stroke.reserve(contour.size());
        for (auto& p : contour) {
            stroke.push_back({
                (double)p.x / (double)(w - 1),
                (double)p.y / (double)(h - 1)
            });
        }
        strokes.push_back(move(stroke));
    }

    cout << "Strokes after filtering: " << strokes.size() << "\n";

    // ── 5. Greedy inter-stroke ordering ───────────────────────────────────────
    //    For each stroke we can traverse it forward or backward.
    //    We pick whichever end is closest to the pen's current position,
    //    flipping the stroke if needed.  This minimises total pen-lift travel.
    size_t N = strokes.size();
    vector<bool> used(N, false);
    vector<vector<Point2D>> ordered;
    ordered.reserve(N);

    // Start from stroke 0
    used[0] = true;
    ordered.push_back(strokes[0]);

    for (size_t i = 1; i < N; i++) {
        const Point2D& pen = ordered.back().back();   // current pen tip

        double best_dist = numeric_limits<double>::max();
        int    best_idx  = -1;
        bool   best_flip = false;

        for (size_t j = 0; j < N; j++) {
            if (used[j]) continue;

            double d_front = dist2(pen, strokes[j].front());
            double d_back  = dist2(pen, strokes[j].back());

            if (d_front < best_dist) {
                best_dist = d_front;
                best_idx  = (int)j;
                best_flip = false;
            }
            if (d_back < best_dist) {
                best_dist = d_back;
                best_idx  = (int)j;
                best_flip = true;
            }
        }

        if (best_idx < 0) break;   // shouldn't happen

        used[best_idx] = true;
        if (best_flip) {
            reverse(strokes[best_idx].begin(), strokes[best_idx].end());
        }
        ordered.push_back(move(strokes[best_idx]));
    }

    cout << "Ordered strokes: " << ordered.size() << "\n";

    // ── 6. Serialise to JSON ──────────────────────────────────────────────────
    json output;
    output["meta"] = {
        {"source",  input_file},
        {"width",   w},          // actual pixel dimensions — use these in SVG
        {"height",  h},          //   to preserve aspect ratio
        {"units",   "normalized"}
    };

    output["strokes"] = json::array();

    for (size_t i = 0; i < ordered.size(); i++) {
        json stroke;
        stroke["id"]   = i;
        stroke["path"] = json::array();
        for (auto& p : ordered[i]) {
            stroke["path"].push_back({p.x, p.y});
        }
        output["strokes"].push_back(stroke);
    }

    ofstream file(output_file);
    if (!file.is_open()) {
        cerr << "ERROR: Could not write to " << output_file << "\n";
        return -1;
    }
    file << output.dump(2);
    file.close();

    cout << "Saved " << ordered.size()
         << " strokes to " << output_file << "\n";
    return 0;
}