// Small command-line adapter to Remi-Coulom/WHR src/CWHR.{h,cpp}.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include "CWHR.h"

int main() {
    whr::CGameCollection games;
    int day, black_won;
    std::string black, white;
    while (std::cin >> day >> black >> white >> black_won) {
        whr::CGame game;
        game.SetDay(day);
        game.SetBlack(games.AddName(black));
        game.SetWhite(games.AddName(white));
        game.SetResult(black_won);
        game.SetKomi(0);
        game.SetHandicap(0);
        games.AddGame(game);
    }
    if (!games.GetGames()) return 1;
    whr::CWHR model(games);
    model.AddAllGames();
    model.InitialPriorWins = 1;
    // GetVirtualWins()/2 is the local Hessian precision for the time link.
    model.LinkStrength = 2 / (60 * std::pow(std::log(10.) / 400, 2));
    model.ResetRatings();
    for (int iteration = 0; iteration < 100; ++iteration) model.OneIterationOverPlayers(0);
    for (int i = 0; i < games.GetPlayers(); ++i)
        std::cout << games.GetName(i) << ' ' << std::setprecision(9)
                  << std::log(model.vpd[model.vLastIndex[i]].Gamma) << '\n';
}
