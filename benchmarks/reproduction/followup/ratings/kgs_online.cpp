#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include "CElo.h"
#include "CIncrementalWHR.h"

int main() {
    whr::CGameCollection games;
    std::string black, white;
    int day, result, cutoff;
    if (!(std::cin >> cutoff)) return 1;
    while (std::cin >> day >> black >> white >> result) {
        whr::CGame g;
        g.SetDay(day);
        g.SetBlack(games.AddName(black));
        g.SetWhite(games.AddName(white));
        g.SetResult(result);
        g.SetKomi(0);
        g.SetHandicap(0);
        games.AddGame(g);
    }
    if (!games.GetGames()) return 1;
    whr::CIncrementalWHR model(games);
    model.GetParameter(0) = 2 / (14 * std::pow(std::log(10.) / 400, 2));
    model.GetParameter(1) = 1.2;
    whr::CElo elo(games);
    elo.GetParameter(0) = 20;
    model.Reset();
    elo.Reset();
    int start = 0;
    while (start < games.GetGames()) {
        int end = start + 1;
        while (end < games.GetGames() && games.GetGame(end).GetDay() == games.GetGame(start).GetDay()) ++end;
        for (int i = start; i < end; ++i) {
            const auto &g = games.GetGame(i);
            double p = model.Predict(0,0,g.GetBlack(),g.GetWhite(),g.GetDay());
            double q = elo.Predict(0,0,g.GetBlack(),g.GetWhite(),g.GetDay());
            if (!std::isfinite(p) || !std::isfinite(q)) return 2;
            std::cout << (g.GetDay() >= cutoff) << ' ' << g.GetResult() << ' '
                      << std::setprecision(10) << p << ' ' << q << '\n';
        }
        for (int i = start; i < end; ++i) {
            model.AddGame(games.GetGame(i));
            elo.AddGame(games.GetGame(i));
        }
        start = end;
    }
}
