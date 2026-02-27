#include <opencv2/opencv.hpp>
#include <vector>
#include <queue>
#include <fstream>
#include <cmath>
#include "json.hpp"

using namespace cv;
using namespace std;
using json = nlohmann::json;

struct Point2D {
    double x;
    double y;
};

double dist(const Point2D& a, const Point2D& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return dx*dx + dy*dy;
}

int main() {

    Mat img = imread("output_small.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Image not found\n";
        return -1;
    }

    int h = img.rows;
    int w = img.cols;

    Mat visited = Mat::zeros(h, w, CV_8U);

    vector<vector<Point2D>> strokes;

    // 8-connected neighbors
    int dx[8] = {-1,0,1,-1,1,-1,0,1};
    int dy[8] = {-1,-1,-1,0,0,1,1,1};

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {

            if (img.at<uchar>(y,x) == 0 && !visited.at<uchar>(y,x)) {

                // BFS to collect connected component
                queue<Point> q;
                q.push(Point(x,y));
                visited.at<uchar>(y,x) = 1;

                vector<Point2D> component;

                while (!q.empty()) {
                    Point p = q.front(); q.pop();

                    component.push_back({
                        (double)p.x / w,
                        (double)p.y / h
                    });

                    for (int k = 0; k < 8; k++) {
                        int nx = p.x + dx[k];
                        int ny = p.y + dy[k];

                        if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                            if (img.at<uchar>(ny,nx) == 0 &&
                                !visited.at<uchar>(ny,nx)) {
                                visited.at<uchar>(ny,nx) = 1;
                                q.push(Point(nx,ny));
                            }
                        }
                    }
                }

                // Order pixels inside component using greedy NN
                if (component.size() > 1) {

                    vector<bool> used(component.size(), false);
                    vector<Point2D> ordered;
                    ordered.reserve(component.size());

                    int current = 0;
                    used[current] = true;
                    ordered.push_back(component[current]);

                    for (size_t i = 1; i < component.size(); i++) {

                        double bestDist = numeric_limits<double>::max();
                        int bestIdx = -1;

                        for (size_t j = 0; j < component.size(); j++) {
                            if (!used[j]) {
                                double d = dist(component[current], component[j]);
                                if (d < bestDist) {
                                    bestDist = d;
                                    bestIdx = j;
                                }
                            }
                        }

                        used[bestIdx] = true;
                        ordered.push_back(component[bestIdx]);
                        current = bestIdx;
                    }

                    strokes.push_back(ordered);
                }
            }
        }
    }

    cout << "Total strokes: " << strokes.size() << endl;

    // ===== JSON Output =====
    json output;
    output["meta"] = {
        {"width", 1.0},
        {"height", 1.0},
        {"units", "normalized"}
    };

    output["strokes"] = json::array();

    for (size_t i = 0; i < strokes.size(); i++) {

        json stroke;
        stroke["id"] = i;
        stroke["path"] = json::array();

        for (auto& p : strokes[i]) {
            stroke["path"].push_back({p.x, p.y});
        }

        output["strokes"].push_back(stroke);
    }

    ofstream file("robot_strokes.json");
    file << output.dump(2);
    file.close();

    cout << "Saved robot_strokes.json\n";

    return 0;
}