#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "polyscope/point_cloud.h"
#include "obj_reader.h"
#include <iostream>
#include <algorithm>
#include <unordered_map>
#include <set>
#include <Eigen/Dense>
#include <chrono>
#include <fstream>
#include <string>

// Ex 2 : boite englobante (min et max sur chaque axe)
void computeBoundingBox(
    const std::vector<glm::vec3> &points,
    glm::vec3 &bmin,
    glm::vec3 &bmax)
{
    if (points.empty())
    {
        return;
    }
    // on part du premier point
    bmin = bmax = points[0];
    for (size_t i = 1; i < points.size(); i++)
    {
        bmin = glm::min(bmin, points[i]);
        bmax = glm::max(bmax, points[i]);
    }
}

// Ex 2 : indice (gx, gy, gz) de la cellule qui contient p
glm::ivec3 getGridCoordinates(const glm::vec3 &p,
                              const glm::vec3 &bmin,
                              float cellSize)
{
    return glm::ivec3(glm::floor((p - bmin) / cellSize));
}

// Ex 3 : donne un numero de groupe a chaque sommet, renvoie le nombre de groupes
int affectationSommetsCellules(std::vector<glm::vec3> &vertices, glm::vec3 &bmin, float &h, int &R, std::vector<int> &vertexCluster)
{
    vertexCluster.resize(vertices.size());
    // cle de la cellule -> numero du groupe
    std::unordered_map<long long, int> table;
    int nextId = 0;
    // R + 1 car les indices vont de 0 a R
    long long B = R + 1;
    for (size_t i = 0; i < vertices.size(); i++)
    {
        glm::ivec3 g = getGridCoordinates(vertices[i], bmin, h);
        // (gx, gy, gz) -> un seul entier
        long long key = g.x + B * (g.y + B * g.z);
        // cellule pas encore vue : nouveau groupe
        if (table.count(key) == 0)
        {
            table[key] = nextId;
            nextId += 1;
        }
        vertexCluster[i] = table[key];
    }
    return nextId;
}

// Ex 4
void calculRepresentants(const std::vector<glm::vec3> &vertices,
                         const std::vector<int> &vertexCluster,
                         int nbClusters,
                         std::vector<glm::vec3> &simplifiedPoints)
{
    std::vector<glm::vec3> sum(nbClusters, glm::vec3(0.0f));
    std::vector<int> count(nbClusters, 0);

    for (size_t i = 0; i < vertices.size(); i++)
    {
        int c = vertexCluster[i];
        sum[c] = sum[c] + vertices[i];
        count[c] = count[c] + 1;
    }

    simplifiedPoints.resize(nbClusters);
    for (int c = 0; c < nbClusters; c++)
    {
        simplifiedPoints[c] = sum[c] / (float)count[c];
    }
}

// 4.5 : representant par QEM
void calculRepresentantsQEM(const std::vector<glm::vec3> &vertices,
                            const std::vector<std::vector<int>> &faces,
                            const std::vector<int> &vertexCluster,
                            int nbClusters,
                            float h,
                            std::vector<glm::vec3> &simplifiedPoints)
{
    // barycentres : point de depart et solution de secours
    std::vector<glm::vec3> barycentres;
    calculRepresentants(vertices, vertexCluster, nbClusters, barycentres);

    // une quadrique par groupe : A (3x3) et b (3)
    std::vector<Eigen::Matrix3d> A(nbClusters, Eigen::Matrix3d::Zero());
    std::vector<Eigen::Vector3d> b(nbClusters, Eigen::Vector3d::Zero());

    for (size_t i = 0; i < faces.size(); i++)
    {
        glm::vec3 p0 = vertices[faces[i][0]];
        glm::vec3 p1 = vertices[faces[i][1]];
        glm::vec3 p2 = vertices[faces[i][2]];

        glm::vec3 nGlm = glm::cross(p1 - p0, p2 - p0);
        float longueur = glm::length(nGlm);
        if (longueur < 1e-12f)
        {
            continue;
        }
        nGlm = nGlm / longueur;
        float d = -glm::dot(nGlm, p0);

        Eigen::Vector3d n(nGlm.x, nGlm.y, nGlm.z);

        for (int k = 0; k < 3; k++)
        {
            int c = vertexCluster[faces[i][k]];
            A[c] += n * n.transpose();
            b[c] += d * n;
        }
    }

    simplifiedPoints.resize(nbClusters);
    for (int c = 0; c < nbClusters; c++)
    {
        simplifiedPoints[c] = barycentres[c];

        if (std::abs(A[c].determinant()) < 1e-6)
        {
            continue;
        }

        Eigen::Vector3d x = A[c].colPivHouseholderQr().solve(-b[c]);
        glm::vec3 xGlm(x(0), x(1), x(2));

        if (glm::length(xGlm - barycentres[c]) > h)
        {
            continue;
        }
        simplifiedPoints[c] = xGlm;
    }
}

// Ex 5
void reconstructionFaces(const std::vector<std::vector<int>> &faces,
                         const std::vector<int> &vertexCluster,
                         std::vector<std::vector<int>> &simplifiedFaces)
{
    simplifiedFaces.clear();
    std::set<std::vector<int>> dejaVues;

    for (size_t i = 0; i < faces.size(); i++)
    {
        int a = vertexCluster[faces[i][0]];
        int b = vertexCluster[faces[i][1]];
        int c = vertexCluster[faces[i][2]];

        if (a == b || b == c || a == c)
        {
            continue;
        }
        std::vector<int> cle = {a, b, c};
        std::sort(cle.begin(), cle.end());

        if (dejaVues.count(cle) == 1)
        {
            continue;
        }
        dejaVues.insert(cle);

        simplifiedFaces.push_back({a, b, c});
    }
}

// Ex 6 : variables globales (utilisees par callback)
std::vector<glm::vec3> vertices;
std::vector<std::vector<int>> faces;
glm::vec3 bmin;
glm::vec3 bmax;
int R = 32;
int nbSommetsSimp = 0;
int nbFacesSimp = 0;
bool utiliserQEM = false;
double tempsMs = 0;

// 5 : ecrit un maillage au format OBJ (indices a partir de 1)
void exportOBJ(const std::string &chemin,
               const std::vector<glm::vec3> &points,
               const std::vector<std::vector<int>> &fs)
{
    std::ofstream f(chemin);
    for (size_t i = 0; i < points.size(); i++)
    {
        f << "v " << points[i].x << " " << points[i].y << " " << points[i].z << "\n";
    }
    for (size_t i = 0; i < fs.size(); i++)
    {
        f << "f " << fs[i][0] + 1 << " " << fs[i][1] + 1 << " " << fs[i][2] + 1 << "\n";
    }
}

// Ex 6 : toute la simplification pour une resolution R
void simplification(int R)
{
    auto debut = std::chrono::high_resolution_clock::now();

    glm::vec3 L = bmax - bmin;
    float h = std::max({L.x, L.y, L.z}) / R;
    std::vector<int> vertexCluster;
    int nbClusters = affectationSommetsCellules(vertices, bmin, h, R, vertexCluster);

    std::vector<glm::vec3> simplifiedPoints;
    calculRepresentants(vertices, vertexCluster, nbClusters, simplifiedPoints);
    if (utiliserQEM)
    {
        calculRepresentantsQEM(vertices, faces, vertexCluster, nbClusters, h, simplifiedPoints);
    }

    std::vector<std::vector<int>> simplifiedFaces;
    reconstructionFaces(faces, vertexCluster, simplifiedFaces);

    auto fin = std::chrono::high_resolution_clock::now();
    tempsMs = std::chrono::duration<double, std::milli>(fin - debut).count();

    nbSommetsSimp = simplifiedPoints.size();
    nbFacesSimp = simplifiedFaces.size();

    auto meshSimp = polyscope::registerSurfaceMesh("simplified mesh", simplifiedPoints, simplifiedFaces);
    meshSimp->resetTransform();
    meshSimp->translate(glm::vec3(1.2f * L.x, 0, 0));
}
void callback()
{

    ImGui::PushItemWidth(100);
    ImGuiIO &io = ImGui::GetIO();

    ImGui::SliderInt("R", &R, 2, 256);
    ImGui::Checkbox("QEM", &utiliserQEM);

    if (ImGui::Button("cool geometry process"))
    {
        simplification(R);
    }

    ImGui::Text("Original : %d sommets, %d faces", (int)vertices.size(), (int)faces.size());
    ImGui::Text("Simplifie : %d sommets, %d faces", nbSommetsSimp, nbFacesSimp);
    ImGui::Text("Temps : %.2f ms", tempsMs);
}

// ---------------------------------------------------------------------------
// Rapport : captures, statistiques et export automatiques (./tp.exe --captures)
// ---------------------------------------------------------------------------
std::string dossierCaptures = "../../captures/";
std::string dossierResultats = "../../resultats/";

void capture(const std::string &nom, bool avecUI = false)
{
    polyscope::ScreenshotOptions opt;
    opt.transparentBackground = false;
    opt.includeUI = avecUI;
    polyscope::screenshot(dossierCaptures + nom + ".png", opt);
}

// camera placee dans la direction dir par rapport au centre de la boite (decalage optionnel sur x)
void vue(glm::vec3 dir, float decalageX = 0.0f, float recul = 1.3f)
{
    glm::vec3 centre = (bmin + bmax) * 0.5f + glm::vec3(decalageX, 0, 0);
    float diag = glm::length(bmax - bmin) + decalageX;
    polyscope::view::lookAt(centre + glm::normalize(dir) * diag * recul, centre);
}

void chargerMaillage(const std::string &nom)
{
    readOBJ("../data/mesh/" + nom + ".obj", vertices, faces);
    computeBoundingBox(vertices, bmin, bmax);
}

polyscope::SurfaceMesh *afficherMaillage(const std::string &nom,
                                         const std::vector<glm::vec3> &pts,
                                         const std::vector<std::vector<int>> &fs,
                                         bool aretes)
{
    auto m = polyscope::registerSurfaceMesh(nom, pts, fs);
    m->resetTransform();
    m->setSurfaceColor(glm::vec3(0.35f, 0.55f, 0.85f));
    // la largeur des aretes est memorisee par nom dans polyscope : on la fixe toujours
    m->setEdgeWidth(aretes ? 1.0 : 0.0);
    return m;
}

// lance les ex 3, 4 (ou 4.5) et 5 et mesure le temps de chaque etape (moyenne sur nbRep)
struct Resultat
{
    std::vector<int> vertexCluster;
    std::vector<glm::vec3> points;
    std::vector<std::vector<int>> faces;
    double tCluster = 0, tRep = 0, tFaces = 0;
    int nbDegeneres = 0, nbDoublons = 0;
};

Resultat simplifierAvecChrono(int R, bool qem, int nbRep)
{
    Resultat res;
    glm::vec3 L = bmax - bmin;
    float h = std::max({L.x, L.y, L.z}) / R;

    for (int rep = 0; rep < nbRep; rep++)
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        int nbClusters = affectationSommetsCellules(vertices, bmin, h, R, res.vertexCluster);
        auto t1 = std::chrono::high_resolution_clock::now();
        if (qem)
            calculRepresentantsQEM(vertices, faces, res.vertexCluster, nbClusters, h, res.points);
        else
            calculRepresentants(vertices, res.vertexCluster, nbClusters, res.points);
        auto t2 = std::chrono::high_resolution_clock::now();
        reconstructionFaces(faces, res.vertexCluster, res.faces);
        auto t3 = std::chrono::high_resolution_clock::now();

        res.tCluster += std::chrono::duration<double, std::milli>(t1 - t0).count() / nbRep;
        res.tRep += std::chrono::duration<double, std::milli>(t2 - t1).count() / nbRep;
        res.tFaces += std::chrono::duration<double, std::milli>(t3 - t2).count() / nbRep;
    }

    // nombre de triangles degeneres et de doublons supprimes
    for (size_t i = 0; i < faces.size(); i++)
    {
        int a = res.vertexCluster[faces[i][0]];
        int b = res.vertexCluster[faces[i][1]];
        int c = res.vertexCluster[faces[i][2]];
        if (a == b || b == c || a == c)
            res.nbDegeneres++;
    }
    res.nbDoublons = (int)faces.size() - res.nbDegeneres - (int)res.faces.size();
    return res;
}

void modeCaptures()
{
    polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::ShadowOnly;
    std::vector<int> resolutions = {8, 16, 32, 64, 128};

    // ---- statistiques + temps pour tous les maillages ----
    std::vector<std::string> maillages = {"bunny", "fandisk", "horse", "lucy", "roal"};
    for (size_t m = 0; m < maillages.size(); m++)
    {
        chargerMaillage(maillages[m]);
        int nbRep = faces.size() > 200000 ? 3 : 10;
        for (int qem = 0; qem <= 1; qem++)
        {
            for (size_t k = 0; k < resolutions.size(); k++)
            {
                int R = resolutions[k];
                Resultat res = simplifierAvecChrono(R, qem == 1, nbRep);
                double rhoV = 1.0 - (double)res.points.size() / vertices.size();
                double rhoF = 1.0 - (double)res.faces.size() / faces.size();
                double total = res.tCluster + res.tRep + res.tFaces;
                std::cout << maillages[m] << (qem ? " qem" : " bary") << " R=" << R
                          << " V " << vertices.size() << "->" << res.points.size()
                          << " F " << faces.size() << "->" << res.faces.size()
                          << " rhoV=" << rhoV << " rhoF=" << rhoF
                          << " degeneres=" << res.nbDegeneres
                          << " t=" << total << " ms" << std::endl;

                // export des maillages simplifies (barycentre pour tous, QEM pour fandisk)
                if (qem == 0 || maillages[m] == "fandisk")
                {
                    exportOBJ(dossierResultats + maillages[m] + "_" + (qem ? "qem" : "bary") + "_R" + std::to_string(R) + ".obj",
                              res.points, res.faces);
                }
            }
        }
    }

    // ---- captures bunny ----
    chargerMaillage("bunny");

    // 4.1 : maillage d'entree
    polyscope::removeAllStructures();
    afficherMaillage("input mesh", vertices, faces, true);
    polyscope::view::resetCameraToHomeView();
    capture("4.1_bunny_input");

    // 4.3 : groupes colores
    for (int R : {8})
    {
        Resultat res = simplifierAvecChrono(R, false, 1);
        polyscope::removeAllStructures();
        auto m = afficherMaillage("input mesh", vertices, faces, false);
        m->addVertexScalarQuantity("cluster", res.vertexCluster, polyscope::DataType::CATEGORICAL)->setEnabled(true);
        polyscope::view::resetCameraToHomeView();
        capture("4.3_bunny_clusters_R" + std::to_string(R));
    }

    // 4.4 : representants sur le maillage d'origine
    for (int R : {16})
    {
        Resultat res = simplifierAvecChrono(R, false, 1);
        polyscope::removeAllStructures();
        auto m = afficherMaillage("input mesh", vertices, faces, false);
        m->setSurfaceColor(glm::vec3(0.8f, 0.8f, 0.8f));
        auto pc = polyscope::registerPointCloud("representants", res.points);
        pc->resetTransform();
        pc->setPointColor(glm::vec3(0.9f, 0.2f, 0.1f));
        pc->setPointRadius(0.006);
        polyscope::view::resetCameraToHomeView();
        capture("4.4_bunny_representants_R" + std::to_string(R));
    }

    // 4.6 / 5.2 : maillage simplifie pour chaque R
    for (size_t k = 0; k < resolutions.size(); k++)
    {
        int R = resolutions[k];
        Resultat res = simplifierAvecChrono(R, false, 1);
        polyscope::removeAllStructures();
        afficherMaillage("simplified mesh", res.points, res.faces, true);
        polyscope::view::resetCameraToHomeView();
        capture("5.2_bunny_R" + std::to_string(R));
    }

    // 4.7 : interface, original et simplifie cote a cote
    polyscope::removeAllStructures();
    auto mOrig = afficherMaillage("input mesh", vertices, faces, false);
    R = 16;
    utiliserQEM = false;
    simplification(R);
    polyscope::getSurfaceMesh("simplified mesh")->setEdgeWidth(1.0);
    polyscope::state::userCallback = callback;
    polyscope::view::setWindowSize(1800, 1000);
    vue(glm::vec3(0, 0.1f, 1), 0.6f * (bmax.x - bmin.x), 0.85f);
    capture("4.7_interface_R16", true);
    polyscope::state::userCallback = nullptr;
    polyscope::view::setWindowSize(1024, 1024);

    // ---- 4.5 : fandisk, barycentre vs QEM ----
    chargerMaillage("fandisk");
    polyscope::removeAllStructures();
    afficherMaillage("input mesh", vertices, faces, true);
    vue(glm::vec3(0.9f, 0.7f, 1.0f));
    capture("4.5_fandisk_input");
    for (int R : {16})
    {
        for (int qem = 0; qem <= 1; qem++)
        {
            Resultat res = simplifierAvecChrono(R, qem == 1, 1);
            polyscope::removeAllStructures();
            afficherMaillage("simplified mesh", res.points, res.faces, true);
            vue(glm::vec3(0.9f, 0.7f, 1.0f));
            capture(std::string("4.5_fandisk_") + (qem ? "qem" : "barycentre") + "_R" + std::to_string(R));
        }
    }

    // ---- 5.2 : structures fines (horse) ----
    chargerMaillage("horse");
    polyscope::removeAllStructures();
    afficherMaillage("input mesh", vertices, faces, false);
    vue(glm::vec3(1.0f, 0.25f, 0.35f), 0.0f, 1.3f);
    capture("5.2_horse_input");
    for (int R : {8, 16})
    {
        Resultat res = simplifierAvecChrono(R, false, 1);
        polyscope::removeAllStructures();
        afficherMaillage("simplified mesh", res.points, res.faces, R <= 16);
        vue(glm::vec3(1.0f, 0.25f, 0.35f), 0.0f, 1.3f);
        capture("5.2_horse_R" + std::to_string(R));
    }

    std::cout << "Captures terminees" << std::endl;
}
int main(int argc, char **argv)
{

    // Options
    polyscope::options::autocenterStructures = true;
    polyscope::view::windowWidth = 1024;
    polyscope::view::windowHeight = 1024;

    // Initialize polyscope
    polyscope::init();

    std::string path = "../data/mesh/bunny.obj";
    if (argc > 1)
    {
        path = argv[1];
    }
    // mode rapport : captures + stats + export, puis on quitte
    if (path == "--captures")
    {
        modeCaptures();
        return 0;
    }
    readOBJ(path, vertices, faces);

    // Ex 1 : infos sur le maillage
    std::cout << "vertices : " << vertices.size() << " faces : " << faces.size() << std::endl;

    computeBoundingBox(vertices, bmin, bmax);

    glm::vec3 L = bmax - bmin;
    std::cout << "bmin : " << bmin.x << " " << bmin.y << " " << bmin.z << std::endl;
    std::cout << "bmax : " << bmax.x << " " << bmax.y << " " << bmax.z << std::endl;
    std::cout << "L : " << L.x << " " << L.y << " " << L.z << std::endl;

    // Ex 2 : taille des cellules
    float h = std::max({L.x, L.y, L.z}) / R;
    std::cout << "R : " << R << " h : " << h << std::endl;

    // Ex 3 : groupes
    std::vector<int> vertexCluster;
    int nbClusters = affectationSommetsCellules(vertices, bmin, h, R, vertexCluster);
    std::cout << "clusters : " << nbClusters << std::endl;

    // Ex 4 : representants
    std::vector<glm::vec3> simplifiedPoints;
    calculRepresentants(vertices, vertexCluster, nbClusters, simplifiedPoints);
    std::cout << "simplifiedPoints : " << simplifiedPoints.size() << std::endl;

    // Ex 5 : nouvelles faces
    std::vector<std::vector<int>> simplifiedFaces;
    reconstructionFaces(faces, vertexCluster, simplifiedFaces);
    std::cout << "simplifiedFaces : " << simplifiedFaces.size() << std::endl;

    auto mesh = polyscope::registerSurfaceMesh("input mesh", vertices, faces);
    mesh->resetTransform();
    // couleur par groupe
    mesh->addVertexScalarQuantity("cluster", vertexCluster, polyscope::DataType::CATEGORICAL)->setEnabled(true);

    auto pc = polyscope::registerPointCloud("representants", simplifiedPoints);
    pc->resetTransform();

    // maillage simplifie, decale a droite
    simplification(R);

    // Add the callback
    polyscope::state::userCallback = callback;

    // Show the gui
    polyscope::show();

    return 0;
}
